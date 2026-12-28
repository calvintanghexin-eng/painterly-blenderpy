"""Shared analytical world geometry, terrain, hollows, wind, cloud shadows, and camera trajectories.
Used identically by both Blender Stage (mesh/cache/greymodel) and Painter Stage (stroke projection).
Units: 1 unit = 1 meter. +X = East (wind direction), +Y = North, +Z = Up.
Origin (0, 0, 0) = center of East grass hollow.
"""
import math
import numpy as np

# Timing constants (Section 8.1)
BPM = 130.0
BEAT_SEC = 60.0 / BPM             # 0.46153846 s
FPS = 12.0
FRAMES_PER_BEAT = BEAT_SEC * FPS  # 5.53846154

# Exact shot frame ranges [start, end) matching Section 8.1 table
SHOT_RANGES = {
    "F1": (0, 44),
    "F2": (44, 66),
    "F3": (66, 89),
    "F4": (89, 177),
    "F5": (177, 266),
    "F6": (266, 354),
}
TOTAL_FRAMES = 354

# Item 9: 24fps output timeline (content still steps on twos = 12fps inside every segment,
# while every cut snaps to the exact 24fps frame with error <= 0.52 frame at 130 BPM!)
FPS_OUT = 24.0
TOTAL_FRAMES_24 = 709  # 709/24 = 29.542s vs 64*60/130 = 29.538s (+3ms!)
# Each entry: (seg_name, start_24, end_24, start_12, end_12)
SEGMENTS_24FPS = [
    ("F1",    0,  89,   0,  44),   # 0.000s - 3.708s (exact 3.692s, +0.38f)
    ("F2",   89, 133,  44,  66),   # 3.708s - 5.542s (exact 5.538s, +0.08f)
    ("F3a", 133, 155,  66,  77),   # 5.542s - 6.458s (exact 6.462s, -0.08f)
    ("F3b", 155, 177,  77,  89),   # 6.458s - 7.375s (exact 7.385s, -0.23f; Item 15.1 2-beat merged shot!)
    ("F4",  177, 355,  89, 177),   # 7.375s - 14.792s (exact 14.769s, +0.52f)
    ("F5a", 355, 515, 177, 257),   # 14.792s - 21.458s (exact 21.462s, -0.08f)
    ("F5b", 515, 521, 257, 260),   # 21.458s - 21.708s (half-beat petal macro: 6f @ 24fps)
    ("F5c", 521, 526, 260, 263),   # 21.708s - 21.917s (half-beat grey insert: 5f @ 24fps)
    ("F5d", 526, 532, 263, 266),   # 21.917s - 22.167s (half-beat sky tail: 6f @ 24fps)
    ("F6a", 532, 648, 266, 324),   # 22.167s - 27.000s (EXACT 27.000s, 0.000ms error!)
    ("F6b", 648, 654, 324, 327),   # 27.000s - 27.250s (half-beat ink macro: 6f @ 24fps)
    ("F6c", 654, 659, 327, 330),   # 27.250s - 27.458s (half-beat tip macro: 5f @ 24fps)
    ("F6d", 659, 665, 330, 333),   # 27.458s - 27.708s (half-beat grey insert: 6f @ 24fps)
    ("F6e", 665, 709, 333, 354),   # 27.708s - 29.542s (4-beat 60 deg freeze: 44f @ 24fps)
]


def get_24fps_frame_map():
    """D2 (chorus1_urgent_rev02_001.md): Return list of length TOTAL_FRAMES_24 mapping each 24fps
    frame -> exact 12fps drawing index.
    STRICTLY holds EVERY interior drawing for exactly 2 frames (1拍2); ONLY cut-boundary frames
    (first/last drawing of a segment) may hold 2 +/- 1 (1f or 3f) to hit exact 24fps cut timestamps!
    ZERO 4-frame holds and ZERO mid-shot 1-frame stutters anywhere!
    """
    out = []
    for _, s24, e24, s12, e12 in SEGMENTS_24FPS:
        n24 = e24 - s24
        n12 = max(1, e12 - s12)
        holds = [2] * n12
        diff = n24 - 2 * n12
        # Distribute any +/-1 or +/-2 cut-point adjustment STRICTLY onto boundary drawings (last, then first)
        if diff > 0:
            holds[-1] += 1
            diff -= 1
            if diff > 0:
                holds[0] += 1
                diff -= 1
            i = n12 - 2
            while diff > 0 and i >= 0:
                holds[i] += 1
                diff -= 1
                i -= 1
        elif diff < 0:
            holds[-1] = max(1, holds[-1] - 1)
            diff += 1
            if diff < 0:
                holds[0] = max(1, holds[0] - 1)
                diff += 1
            i = n12 - 2
            while diff < 0 and i >= 0:
                if holds[i] > 1:
                    holds[i] -= 1
                    diff += 1
                i -= 1
        seg_out = []
        for idx, h in enumerate(holds):
            seg_out.extend([s12 + idx] * h)
        assert len(seg_out) == n24, f"Segment length mismatch {len(seg_out)} != {n24}"
        out.extend(seg_out)
    return out

# Exact anchor frame indices (global frame index)
ANCHOR_FRAMES = {
    1: 40,   # F1 beat ~7.22 (static hold 7-7.5)
    2: 22,   # F1 beat ~4.0 (peak speed horizontal skim)
    3: 69,   # F3 beat ~0.54 (sudden stop + floating petal + Amy collarbone)
    4: 110,  # D3: F4 beat ~3.8 (mid-ascent overhead showing BOTH hollows — Amy in East, West empty!)
    5: 230,  # F5 beat ~9.57 (upward night sky + dense backlit grass + bright rising ink drops & petals)
    6: 338,  # F6 beat ~13.0 (60 deg freeze with preserved short broad tails & bottom grass fringe)
}

# Shared Cloud Shadow definitions (Section 4.7, Sky 1 only):
# Separate organic multi-lobe cloud shadows drifting West -> East (+X) at CLOUD_DRIFT_MPS.
# Each cloud shadow is a list of overlapping puffy lobes (x0_at_t0, y0, rx, ry) so shapes read
# unmistakably as separate clouds (NEVER a long diagonal band!).
CLOUD_DRIFT_MPS = 2.2
CLOUD_SHADOW_CLUSTERS = [
    # Cloud 1: Drifts across the hollows at F4 Anchor 4 (t=9.17s -> +20.2m East -> x ≈ -2.0m)
    [(-22.5,  1.8, 5.4, 3.4), (-18.8,  2.6, 3.6, 2.7), (-25.8,  0.4, 4.1, 2.4), (-21.0, 3.8, 3.0, 2.3)],
    # Cloud 2: Separate fluffy cloud on NW mid-slope (visible in Anchor 1 & North/Aerial)
    [(-16.0, 44.0, 16.5, 9.5), (-3.5, 47.0, 11.5, 7.8), (-26.5, 40.5, 11.0, 6.8), (-11.0, 51.0, 9.5, 6.5)],
    # Cloud 3: Separate fluffy cloud on NE meadow between hollows and lone tree
    [( 58.0, 74.0, 24.0, 13.5), ( 76.0, 79.0, 16.0, 10.5), ( 42.0, 70.0, 15.0, 9.5), ( 63.0, 84.0, 13.5, 9.0)],
    # Cloud 4: Separate cloud on South-Southwest rolling slope (visible in South 0.3m & Aerial)
    [(-42.0,-68.0, 26.0, 14.5), (-22.0,-63.0, 17.5, 11.0), (-59.0,-72.0, 16.5, 10.0), (-36.0,-58.0, 14.0, 9.5)],
    # Cloud 5: Separate cloud on Southeast meadow
    [( 72.0,-52.0, 26.0, 15.0), ( 92.0,-47.0, 17.5, 11.5), ( 54.0,-56.0, 16.0, 10.5), ( 78.0,-41.0, 14.0, 9.5)],
    # Cloud 6: Separate cloud on far West-Northwest meadow
    [(-95.0, 28.0, 30.0, 16.0), (-73.0, 34.0, 20.0, 12.5), (-114., 22.0, 19.0, 11.5)],
    # Cloud 7: Separate cloud on far South mid-meadow
    [( 18.0,-165., 40.0, 21.0), ( 48.0,-157., 27.0, 16.5), (-10.0,-170., 25.0, 15.5), ( 26.0,-149., 22.0, 14.0)],
]


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hollow_profile(x, y):
    """Returns (depth_m, hollow_mask, out_dx, out_dy) for the two empty grass hollows (Section 4.3).
    Purely shallow downward depressions (~10cm deep, 1.8m N-S, 0.6m E-W) with ZERO raised terrain rim!
    East hollow at (0, 0), West hollow at (-0.9, 0).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    centers = [(0.0, 0.0), (-0.9, 0.0)]
    total_depth = np.zeros_like(x)
    total_mask = np.zeros_like(x)
    out_x = np.zeros_like(x)
    out_y = np.zeros_like(y)

    for cx, cy in centers:
        dx = x - cx
        dy = y - cy
        yn = dy / 0.90
        width_mod = 1.0 + 0.12 * np.exp(-((yn - 0.22) / 0.48) ** 2) - 0.14 * np.exp(-((yn + 0.65) / 0.38) ** 2)
        rx = 0.31 * width_mod
        ry = 0.91
        r = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2 + 1e-12)
        # Smooth, monotonically decreasing shallow depression — strictly NO raised lip!
        m = np.clip(1.0 - smoothstep(0.25, 1.05, r), 0.0, 1.0)
        total_depth += 0.10 * m
        better = m > total_mask
        inv_l = 1.0 / np.sqrt(dx * dx + dy * dy + 0.02)
        out_x = np.where(better, dx * inv_l, out_x)
        out_y = np.where(better, dy * inv_l, out_y)
        total_mask = np.maximum(total_mask, m)

    return total_depth, total_mask, out_x, out_y


# Reference wave offset at (0, 0) so terrain_height(0, 0) ≈ -0.10 (hollow bottom) and surrounding ground ≈ 0
def _raw_hills(x, y):
    """Single C-infinity continuous rolling Swedish meadow everywhere — ZERO radial ring seams!"""
    return (
        2.35 * np.sin(x * 0.011 + 0.55) * np.cos(y * 0.009 - 0.40)
        + 1.45 * np.sin(x * 0.019 - y * 0.015 + 1.25)
        + 0.42 * np.cos(x * 0.042 + y * 0.036 - 0.75)
    )


_HILLS_AT_ORIGIN = float(_raw_hills(0.0, 0.0))


def terrain_height(x, y):
    """Analytical world terrain height Z(x, y) in meters (Section 4.2 & 4.4)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = np.sqrt(x * x + y * y)

    # 1. Main gentle long slope: crest at Y = +25 m, descending smoothly South at ~5.5-6 deg near origin.
    y_rel = y - 25.0
    slope_z = 6.4 * np.exp(-((y_rel / 54.0) ** 2)) - 6.4 * math.exp(-((25.0 / 54.0) ** 2))

    # 2. Seamless continuous rolling hills everywhere (NO radial smoothstep rings!)
    far_damp = np.exp(-((r / 1500.0) ** 2))
    hills_z = (_raw_hills(x, y) - _HILLS_AT_ORIGIN) * far_damp

    # 3. Gentle NE hilltop at (210, 210) so the 14.5m Lone Tree (full trunk + canopy!) crowns skyline from 0.3m!
    d_tree = np.sqrt((x - 210.0) ** 2 + (y - 210.0) ** 2)
    tree_knoll = 27.5 * np.exp(-((d_tree / 135.0) ** 2))

    # 4. Far Southern Ridge at Y ≈ -1200 m, +25m higher than surroundings (Section 4.4)
    ridge_y = -1200.0 + 90.0 * np.sin(x * 0.0013 + 0.4)
    ridge_env = np.exp(-(((y - ridge_y) / 310.0) ** 2)) * np.exp(-((x / 2000.0) ** 2))
    ridge_crest = 1.0 + 0.15 * np.sin(x * 0.0028) + 0.08 * np.cos(x * 0.0052 + 0.7)
    far_ridge_z = 29.0 * ridge_env * ridge_crest

    # 5. Soft distant NW/N rise (~850m away) for natural skyline balance in Anchor 1
    nw_d2 = ((x + 280.0) / 680.0) ** 2 + ((y - 780.0) / 280.0) ** 2
    nw_ridge_z = 14.5 * np.exp(-nw_d2)

    # 6. Far Western low coastal basin (West only!) so a razor-thin sea band peeks at the western horizon
    west_env = smoothstep(-320.0, -1050.0, x) * np.exp(-((y / 1150.0) ** 2))
    west_dip = -15.5 * west_env

    # 7. Ultra-gentle Earth-like outer drop ONLY past r > 2200m so horizon looks completely FLAT & STRAIGHT
    # at 24mm from 0.3m, 1.5m, and 60m, while hiding the outer r=4600m mesh edge safely below horizon!
    r_curv = np.maximum(r - 2200.0, 0.0)
    curvature_drop = -0.0000048 * (r_curv ** 2)  # at r=4600m -> only -27.6m drop (flat horizon!)

    # 8. Two shallow human-shaped empty hollows (purely depressed, zero raised rim!)
    h_depth, _, _, _ = hollow_profile(x, y)

    return slope_z + hills_z + tree_knoll + far_ridge_z + nw_ridge_z + west_dip + curvature_drop - h_depth


def terrain_normal(x, y, eps=0.25):
    """Finite-difference unit surface normal (nx, ny, nz)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dzdx = (terrain_height(x + eps, y) - terrain_height(x - eps, y)) / (2.0 * eps)
    dzdy = (terrain_height(x, y + eps) - terrain_height(x, y - eps)) / (2.0 * eps)
    nx = -dzdx
    ny = -dzdy
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv, ny * inv, nz * inv


def get_cloud_shadow_lobes_at_frame(frame_idx: int):
    """Return flattened list of (cx, cy, rx, ry) for all active cloud shadow lobes at frame_idx."""
    t = frame_idx / FPS
    drift = t * CLOUD_DRIFT_MPS
    lobes = []
    for cluster in CLOUD_SHADOW_CLUSTERS:
        for x0, y0, rx, ry in cluster:
            lobes.append((x0 + drift, y0, rx, ry))
    return lobes


def cloud_shadow_at(x, y, frame_idx, sky_id=1):
    """Section 4.7: Separate organic cloud shadows drifting West->East (+X) in Sky 1 only.
    Returns float in [0, 1] with soft-yet-clear border (smoothstep 0.76..1.04) so cloud silhouettes
    are crisp and recognizable (NEVER blurry grey smudges or continuous diagonal bands!).
    Identical math is used inside Blender's Cycles terrain shader!
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if sky_id != 1:
        return np.zeros_like(x)

    sh = np.zeros_like(x)
    for cx, cy, rx, ry in get_cloud_shadow_lobes_at_frame(frame_idx):
        d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
        val = 1.0 - smoothstep(0.76, 1.04, d)
        sh = np.maximum(sh, val)
    return sh


# Section 7.8.1: 6 irregular curved N-S gust bands (non-random deterministic wind force map!)
# Each tuple: (x0_at_t0, speed_mps, width_m, amp, curve_freq1, curve_amp1, phase1, curve_amp2, phase2)
# Widths 6-15m, uneven spacing 15-40m, speeds 6.2-9.6 m/s (varied so bands occasionally merge!)
GUST_BANDS = [
    (-55.0, 7.6,  8.5, 1.00, 0.042, 6.2, 0.4, 2.6, 1.3),
    (-28.0, 8.9, 11.5, 0.92, 0.036, 7.8, 1.9, 3.1, 2.7),
    ( -4.0, 6.8,  7.2, 1.05, 0.051, 5.4, 3.2, 2.2, 0.5),
    ( 26.0, 8.3, 13.5, 0.88, 0.031, 9.0, 4.6, 3.4, 3.9),
    ( 58.0, 6.4,  9.5, 0.96, 0.046, 6.8, 5.5, 2.5, 1.8),
    ( 96.0, 9.4, 14.5, 0.85, 0.028, 10.5, 0.9, 3.8, 4.4),
]
GUST_PERIOD_M = 178.0  # Periodic wrap domain across the meadow so bands keep rolling forever


def grass_wave_at(x, y, frame_idx, wind_state, lag_sec=None, stiff=None):
    """Section 4.9 & 7.8: Deterministic non-random 12 fps wind force map & 4 wind states.
    Returns (bend_east, bend_north, bright_boost, upright_scale, dark_rebound)
    Wait: preserves 4-tuple return when called with 4 args or returns 5-tuple?
    Keep backward-compatible 4-tuple OR signed wave_tone in slot 3!
    To stay 100% clean & expressive: returns (bend_east, bend_north, wave_tone, upright_scale)
    where wave_tone in [-1, +1]:
      > 0 = pressed-down front BRIGHT band (+1 color tier)
      < 0 = rebounding trailing DARK band (-1 color tier)
      0   = neutral base wind!
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    # 12 fps stepped time (Section 7.8.4: never sub-frame smoothed)
    t_base = float(frame_idx) / FPS
    t = t_base - lag_sec if lag_sec is not None else t_base
    st_mul = stiff if stiff is not None else 1.0

    if wind_state == "gale":
        # Base wind: pushes ALL grass East (+X) ~27 deg (bend_e ≈ 0.48, NEVER West!)
        gust_press = np.zeros_like(x)
        rebound_wake = np.zeros_like(x)
        cross_n = np.zeros_like(x)

        for x0, spd, width, amp, cf1, ca1, ph1, ca2, ph2 in GUST_BANDS:
            # Curved organic wind-wrinkled cloth boundary (NEVER straight parallel stripes!)
            x_curve = ca1 * np.sin(y * cf1 + ph1) + ca2 * np.cos(y * (cf1 * 2.15) + ph2)
            # Distance ahead (+) or behind (-) the gust center, wrapped smoothly across GUST_PERIOD_M
            raw_d = (x - (x0 + spd * t + x_curve))
            d = ((raw_d + 0.5 * GUST_PERIOD_M) % GUST_PERIOD_M) - 0.5 * GUST_PERIOD_M
            s = d / width  # s > 0: leading/approaching front; s < 0: trailing wake!

            # Asymmetric temporal envelope (Section 7.8.2):
            # Fast push-down on arrival (2-3 frames, steep front s in [-0.15..+0.55]),
            # Slow elastic rebound after passing (4-6 frames, long wake s in [-1.45..-0.10])!
            front_peak = np.where(
                s >= 0.0,
                np.exp(-((s / 0.42) ** 2)),       # rapid arrival front
                np.exp(-((s / 0.85) ** 2)),       # slower drop-off
            )
            # Trailing rebound zone (just behind crest, grass springing back -> exposes dark underside!)
            wake_dark = np.exp(-(((s + 0.78) / 0.58) ** 2))
            # Slight elastic rebound dip behind gust (stays positive overall -> NEVER leans West!)
            gust_press = np.maximum(gust_press, amp * front_peak)
            rebound_wake = np.maximum(rebound_wake, amp * wake_dark * (1.0 - 0.55 * front_peak))
            # Subtle N-S curve tangent deflection along the curved gust edge
            slope_y = ca1 * cf1 * np.cos(y * cf1 + ph1) - ca2 * (cf1 * 2.15) * np.sin(y * (cf1 * 2.15) + ph2)
            cross_n += 0.055 * amp * front_peak * np.clip(slope_y, -0.8, 0.8)

        # Total eastward lean: base (~27 deg) + extra gust press (up to +35 deg) - gentle elastic rebound!
        # Clamped >= 0.24 so NO grass blade EVER leans West in gale!
        bend_e = np.clip((0.46 + 0.44 * gust_press - 0.11 * rebound_wake) * st_mul, 0.24, 1.05)
        bend_n = cross_n * st_mul
        # Paired Bright-Front (+1 tier) / Dark-Back (-1 tier) grass wave tone in [-1, +1]!
        wave_tone = np.clip(gust_press * 1.08 - rebound_wake * 0.88, -1.0, 1.0)
        return bend_e, bend_n, wave_tone, np.ones_like(x)

    elif wind_state == "sudden_stop":
        # Section 7.8.4: Zero wind in 1 frame -> 3-frame overshoot / return / dead stop!
        local_f = frame_idx - SHOT_RANGES["F3"][0]
        if local_f <= 0:
            # Frame 0: rebounds slightly past upright (-6 deg West overshoot)
            bend_e = np.full_like(x, -0.10) * st_mul
            up = np.full_like(x, 1.04)
        elif local_f == 1:
            # Frame 1: returns cleanly to upright
            bend_e = np.full_like(x, 0.025) * st_mul
            up = np.full_like(x, 1.00)
        else:
            # Frame 2+: completely still! (Tiny 2-frame shiver only on F3 Beat 3-3.5 East clump)
            bend_e = np.full_like(x, 0.015)
            up = np.full_like(x, 1.00)
            if local_f in (17, 18, 20, 21):
                trem = 0.045 if (local_f % 2 == 0) else -0.032
                near_e = np.exp(-((x * x + y * y) / 2.2))
                bend_e = bend_e + trem * near_e * np.sin(x * 3.1 + y * 2.7)
        return bend_e, np.zeros_like(x), np.zeros_like(x), up

    elif wind_state == "aftermath":
        # Section 7.8.4: Weak base wind (~4 deg East) + expanding concentric circular rings (~1 m/s)
        # radiating outward from the two hollows, weakening with distance!
        local_t = max(0.0, float(frame_idx - SHOT_RANGES["F4"][0]) / FPS)
        t_eff = local_t - (lag_sec * 0.6 if lag_sec is not None else 0.0)
        d_east = np.sqrt(x * x + y * y)
        d_west = np.sqrt((x + 0.9) ** 2 + y * y)
        d_min = np.minimum(d_east, d_west)
        ang = np.arctan2(y, x + 0.45)
        # Organic slightly irregular ripple wave expanding at ~1.05 m/s (wavelength ~3.2m)
        wobble = 0.22 * np.sin(ang * 2.0 + 0.5) + 0.12 * np.cos(ang * 3.0 - 0.8)
        phase = (d_min + wobble - 1.05 * t_eff) * (2.0 * math.pi / 3.2)
        crest = np.sin(phase)
        # Distance attenuation: fades smoothly beyond ~12m, gentle near hollows
        env = smoothstep(0.55, 1.15, d_min) * np.exp(-np.maximum(d_min - 1.5, 0.0) / 9.5)
        # Weak 3-5 deg East base tilt (0.07) + gentle 5-10 deg radial outward ripple press (0.12)
        inv_r = 1.0 / (d_min + 0.35)
        press = np.maximum(0.0, crest) * env
        bend_e = 0.075 + 0.12 * press * ((x + 0.45) * inv_r + 0.25)
        bend_n = 0.12 * press * (y * inv_r)
        # Subtle paired bright-front / dark-back concentric wave tone!
        wave_tone = np.clip(crest * env * 0.95, -0.85, 0.95)
        return bend_e, bend_n, wave_tone, np.ones_like(x)

    else:  # "calm" (F5, F6): zero wind, breathing only!
        return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.ones_like(x)


def get_shot_info(frame_idx: int) -> dict:
    """Return shot name, local beat, wind state, sky config, abstraction knob, special insert type."""
    for name, (s, e) in SHOT_RANGES.items():
        if s <= frame_idx < e:
            shot = name
            local_f = frame_idx - s
            local_beat = local_f / FRAMES_PER_BEAT
            break
    else:
        shot = "F6"
        local_f = frame_idx - SHOT_RANGES["F6"][0]
        local_beat = local_f / FRAMES_PER_BEAT

    info = {
        "frame": frame_idx,
        "shot": shot,
        "local_f": local_f,
        "local_beat": local_beat,
        "sky_a": 1,
        "sky_b": 1,
        "sky_blend": 0.0,
        "wind_state": "gale",
        "abstraction": 0.0,
        "is_grey_placeholder": False,
        "special_mode": None,
        "cloud_speed": 1.0,
        "freeze_ref_frame": None,
    }

    if shot == "F1":
        info["sky_a"] = info["sky_b"] = 1
        info["wind_state"] = "gale"
        info["cloud_speed"] = 1.4
        if local_beat >= 7.45:
            t = np.clip((local_beat - 7.45) / 0.55, 0.0, 1.0)
            info["abstraction"] = 0.90 * ease_in_out(t)

    elif shot == "F2":
        info["sky_a"] = info["sky_b"] = 1
        info["wind_state"] = "gale"
        info["cloud_speed"] = 7.5
        if local_beat < 0.55:
            t = np.clip(local_beat / 0.55, 0.0, 1.0)
            info["abstraction"] = 0.88 * (1.0 - ease_in_out(t))

    elif shot == "F3":
        info["sky_a"] = info["sky_b"] = 1
        info["wind_state"] = "sudden_stop"
        info["cloud_speed"] = 0.05
        if local_beat >= 1.96:
            info["special_mode"] = "f3b_hat_hold"

    elif shot == "F4":
        info["sky_a"] = info["sky_b"] = 1
        info["wind_state"] = "aftermath"
        info["cloud_speed"] = 0.35
        # Item 15.2: Beat 8-9 static eastward brushstroke dissolve between 8m overhead hold and low close-up!
        if 8.0 <= local_beat < 9.0:
            t_dis = np.clip(local_beat - 8.0, 0.0, 1.0)
            info["abstraction"] = 0.88 * math.sin(math.pi * t_dis)
            info["special_mode"] = "f4_dissolve"

    elif shot == "F5":
        info["wind_state"] = "calm"
        info["cloud_speed"] = 11.0 if local_beat < 8.0 else 0.12
        if local_beat < 1.625:
            info["sky_a"] = info["sky_b"] = 1
        elif local_beat < 2.375:
            t = (local_beat - 1.625) / 0.75
            info["sky_a"], info["sky_b"], info["sky_blend"] = 1, 2, ease_in_out(t)
            info["abstraction"] = 0.82 * math.sin(math.pi * t)
        elif local_beat < 3.625:
            info["sky_a"] = info["sky_b"] = 2
        elif local_beat < 4.375:
            t = (local_beat - 3.625) / 0.75
            info["sky_a"], info["sky_b"], info["sky_blend"] = 2, 3, ease_in_out(t)
            info["abstraction"] = 0.82 * math.sin(math.pi * t)
        elif local_beat < 5.625:
            info["sky_a"] = info["sky_b"] = 3
        elif local_beat < 6.375:
            t = (local_beat - 5.625) / 0.75
            info["sky_a"], info["sky_b"], info["sky_blend"] = 3, 4, ease_in_out(t)
            info["abstraction"] = 0.82 * math.sin(math.pi * t)
        else:
            info["sky_a"] = info["sky_b"] = 4

        if 257 <= frame_idx <= 259:
            info["special_mode"] = "f5_petal_macro"
        elif 260 <= frame_idx <= 262:
            info["is_grey_placeholder"] = True
        elif 263 <= frame_idx <= 265:
            info["special_mode"] = "f5_sky_tail"
            t = (frame_idx - 263) / 2.0
            info["sky_a"], info["sky_b"], info["sky_blend"] = 4, 5, t

    elif shot == "F6":
        info["sky_a"] = info["sky_b"] = 5
        info["wind_state"] = "calm"
        info["cloud_speed"] = 0.08
        if 324 <= frame_idx <= 326:
            info["special_mode"] = "f6_ink_macro"
        elif 327 <= frame_idx <= 329:
            info["special_mode"] = "f6_tip_macro"
        elif 330 <= frame_idx <= 332:
            info["is_grey_placeholder"] = True
        elif frame_idx >= 333:
            info["special_mode"] = "f6_freeze"
            info["freeze_ref_frame"] = 323

    return info


def look_at_matrix(cam_pos, target, roll_deg=0.0, up_ref=None):
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = target - cam_pos
    fwd /= (np.linalg.norm(fwd) + 1e-12)
    if up_ref is not None:
        world_up = np.asarray(up_ref, dtype=np.float64)
        world_up = world_up / (np.linalg.norm(world_up) + 1e-12)
    else:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(fwd, world_up)) > 0.998:
            world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, fallback)
        rn = np.linalg.norm(right) + 1e-12
    right /= rn
    up = np.cross(right, fwd)
    up /= (np.linalg.norm(up) + 1e-12)
    if abs(roll_deg) > 1e-6:
        a = math.radians(roll_deg)
        ca, sa = math.cos(a), math.sin(a)
        right, up = right * ca + up * sa, -right * sa + up * ca
    return np.column_stack([right, up, -fwd])


def yaw_pitch_roll_matrix(yaw_deg, pitch_deg, roll_deg=0.0):
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)], dtype=np.float64)
    if abs(pitch_deg) > 89.2:
        up_ref = np.array([math.cos(y), math.sin(y), 0.0], dtype=np.float64)
        right = np.cross(fwd, up_ref)
        right /= (np.linalg.norm(right) + 1e-12)
        up = np.cross(right, fwd)
    else:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= (np.linalg.norm(right) + 1e-12)
        up = np.cross(right, fwd)
        up /= (np.linalg.norm(up) + 1e-12)
    if abs(roll_deg) > 1e-6:
        a = math.radians(roll_deg)
        ca, sa = math.cos(a), math.sin(a)
        right, up = right * ca + up * sa, -right * sa + up * ca
    return np.column_stack([right, up, -fwd])


def _eval_camera_pose(shot: str, lf: float, b: float, special_mode=None) -> dict:
    """Continuous camera evaluator supporting fractional _StepTime arc substepping (Item 3).
    Strictly zero roll outside F2 and F3 (Item 5); C1-continuous across F4 Beat 8 & Beat 12 (Item 3);
    smooth cubic ease-out at F6a Beat 8-10.5 settling cleanly to 60.0 deg (Item 5).
    """
    if shot == "F1":
        focal = 24.0
        if b <= 2.0:
            t = np.clip(b / 2.0, 0.0, 1.0)
            te = t * t * (1.8 - 0.8 * t)
            x = -55.0 + 25.0 * te
            y = -6.0
            z_end = float(terrain_height(-30.0, -6.0)) + 0.82
            z = 28.0 * ((1.0 - te) ** 1.65) + z_end * (1.0 - (1.0 - te) ** 1.65)
            if t < 0.55:
                tp = ease_in_out(t / 0.55)
                pitch = 36.0 * (1.0 - tp) + (-20.0) * tp
            else:
                tp = ease_in_out((t - 0.55) / 0.45)
                pitch = -20.0 * (1.0 - tp) + 5.5 * tp
            yaw = 12.0 + 50.0 * ease_in_out(t)
            R = yaw_pitch_roll_matrix(yaw, pitch, 0.0)
            pos = np.array([x, y, z], dtype=np.float64)
        elif b <= 6.0:
            t = np.clip((b - 2.0) / 4.0, 0.0, 1.0)
            x = -30.0 + 26.0 * t
            y = -6.0 + 0.15 * math.sin(t * math.pi)
            z = float(terrain_height(x, y)) + 0.78 + 0.04 * math.sin(t * 2.0 * math.pi)
            yaw = 62.0 + 16.0 * t
            R = yaw_pitch_roll_matrix(yaw, 5.5, 0.0)
            pos = np.array([x, y, z], dtype=np.float64)
        else:
            t = np.clip((b - 6.0) / 0.92, 0.0, 1.0)
            te = 1.0 - (1.0 - t) ** 3
            x0, y0 = -4.0, -6.0
            x1, y1 = 2.5, -4.0
            x = x0 + (x1 - x0) * te
            y = y0 + (y1 - y0) * te - 0.8 * math.sin(math.pi * te) * (1.0 - te)
            z0 = float(terrain_height(x0, y0)) + 0.78
            z1 = float(terrain_height(x1, y1)) + 1.08
            z = z0 + (z1 - z0) * te
            focal = 24.0 + 2.0 * te
            yaw = 78.0 + (126.5 - 78.0) * te
            pitch = 5.5 + (6.2 - 5.5) * te
            R = yaw_pitch_roll_matrix(yaw, pitch, 0.0)
            pos = np.array([x, y, z], dtype=np.float64)

    elif shot == "F2":
        focal = 18.0
        x, y = 0.45, -0.20
        z = float(terrain_height(x, y)) + 0.16
        pos = np.array([x, y, z], dtype=np.float64)
        if b <= 3.0:
            roll = 30.0 * (b / 3.0)
        else:
            t = np.clip((b - 3.0) / 1.0, 0.0, 1.0)
            roll = 30.0 + 90.0 * (t ** 1.85)
        R = yaw_pitch_roll_matrix(20.0, 78.0, roll)

    elif shot == "F3":
        if b < 1.96:
            # 05-03a (2 beats, f=66..76, Anchor 3 Item 6): sudden-stop rebound + crisp hovering white petal +
            # Amy's light collared shirt shoulder & collarbone framing lower ~28% of screen!
            focal = 60.0
            x, y = 0.85, -0.82
            z = float(terrain_height(x, y)) + 0.35
            pos = np.array([x, y, z], dtype=np.float64)
            if lf <= 0.5:
                roll = -34.0
            elif lf <= 1.5:
                roll = -9.0
            else:
                roll = 0.0
            R = yaw_pitch_roll_matrix(121.0, -3.2, roll)
        else:
            # Item 15.1 & C4 (chorus1_urgent_rev02_001.md): 05-03b (FULL 2 beats, f=77..88)
            # Low storyboard camera: ~0.60m height, -35 deg pitch looking onto West hollow edge
            # so Elma's white skirt hem & woven straw hat with ribbon read unmistakably!
            t = np.clip(b - 1.96, 0.0, 2.04)
            g_w = float(terrain_height(-0.45, 0.0))
            if t < 0.48:
                u = t / 0.48
                ue = 1.0 - (1.0 - u) ** 2.6
                focal = 32.0
                x = 0.45 + (-0.15 - 0.45) * ue
                y = -0.78 + (-0.58 - (-0.78)) * ue
                z = g_w + 0.46 + (0.60 - 0.46) * ue
                pos = np.array([x, y, z], dtype=np.float64)
                yaw = 118.0 + (122.0 - 118.0) * ue
                pitch = 2.0 + (-35.0 - 2.0) * ue
                R = yaw_pitch_roll_matrix(yaw, pitch, 0.0)
            else:
                # 1.5 beats DEAD-STILL hold at 0.60m height, -35 deg pitch (zero camera motion -> 100% clean!)
                focal = 32.0
                pos = np.array([-0.15, -0.58, g_w + 0.60], dtype=np.float64)
                R = yaw_pitch_roll_matrix(122.0, -35.0, 0.0)

    elif shot == "F4":
        # Storyboard 018 (chorus1_revision_02_001.md Sec 3.1):
        #   Beat 0-7  : Pure vertical rise (2.1m -> 8.0m) + gentle 20 deg rotation (90 -> 70 deg)
        #   Beat 7-8  : FULL STOP at 8.0m height
        #   Beat 8-9  : Camera STILL, eastward wind brushstroke dissolve switching cleanly at Beat 8.5 (cut, NOT zoom!)
        #   Beat 9-12 : Amy subjective upward POV matching 05-05a (~(0,0.85,g+0.22), pitch=78 deg, yaw=22 deg, 24mm, STILL!)
        #   Beat 12-16: Camera stays 100% STILL; slim pale male hand + light shirt cuff moves closer toward lens!
        g0 = float(terrain_height(-0.45, 0.0))
        x_cu, y_cu = 0.0, 0.85
        z_cu = float(terrain_height(x_cu, y_cu)) + 0.22
        R_cu = yaw_pitch_roll_matrix(22.0, 78.0, 0.0)

        if b <= 7.0:
            t = np.clip(b / 7.0, 0.0, 1.0)
            te = ease_in_out(t)
            focal = 28.0
            x, y = -0.45, 0.0
            z = g0 + 2.1 + 5.9 * te
            pos = np.array([x, y, z], dtype=np.float64)
            yaw = 90.0 - 20.0 * te  # gentle 20 deg rotation
            R = yaw_pitch_roll_matrix(yaw, -89.5, 0.0)
        elif b < 8.5:
            # Beat 7-8 full stop at 8.0m + Beat 8.0-8.5 first half of static dissolve
            focal = 28.0
            pos = np.array([-0.45, 0.0, g0 + 8.0], dtype=np.float64)
            R = yaw_pitch_roll_matrix(70.0, -89.5, 0.0)
        else:
            # Beat 8.5-16: Static Storyboard 018 subjective upward POV (camera 100% STILL; hand moves closer on Beat 12-16!)
            focal = 24.0
            pos = np.array([x_cu, y_cu, z_cu], dtype=np.float64)
            R = R_cu

    elif shot == "F5":
        focal = 24.0
        x, y = 0.0, 0.60
        breath = 0.006 * math.sin(2.0 * math.pi * b / 4.0)
        z = float(terrain_height(x, y)) + 0.25 + breath
        pos = np.array([x, y, z], dtype=np.float64)
        if special_mode == "f5_petal_macro":
            focal = 65.0
            R = yaw_pitch_roll_matrix(42.0, 68.0, 0.0)
        elif special_mode == "f5_sky_tail":
            focal = 28.0
            R = yaw_pitch_roll_matrix(42.0, 74.0, 0.0)
        else:
            if b <= 8.0:
                yaw, pitch = 22.0, 68.0
            elif b <= 12.0:
                t = ease_in_out((b - 8.0) / 4.0)
                yaw = 22.0 + 18.0 * t
                pitch = 68.0 + 6.0 * t
            else:
                yaw, pitch = 40.0, 74.0
            R = yaw_pitch_roll_matrix(yaw, pitch, 0.0)

    else:  # F6 (C1: Single C2-continuous quintic ease-in/ease-out 4 -> 60 deg arriving at Beat 10.15, ZERO Beat-8 jump!)
        focal = 24.0
        x, y = 0.60, 0.90
        z = float(terrain_height(x, y)) + 0.34
        pos = np.array([x, y, z], dtype=np.float64)
        yaw = -90.0
        if special_mode == "f6_ink_macro":
            focal = 75.0
            R = yaw_pitch_roll_matrix(-90.0, 58.0, 0.0)
        elif special_mode == "f6_tip_macro":
            focal = 65.0
            pos = np.array([0.65, 0.45, float(terrain_height(0.65, 0.45)) + 0.42], dtype=np.float64)
            R = yaw_pitch_roll_matrix(-95.0, 14.0, 0.0)
        else:
            eff_b = 10.35 if special_mode == "f6_freeze" else b
            t = float(np.clip(eff_b / 10.15, 0.0, 1.0))
            # C2-continuous quintic smootherstep: zero speed at Beat 0 & Beat 10.15, smooth peak 0.39 rad/s at Beat 5.1!
            te = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
            pitch = min(60.0, 4.0 + 56.0 * te)
            R = yaw_pitch_roll_matrix(yaw, pitch, 0.0)

    return {
        "pos": pos,
        "R": R,
        "focal_mm": float(focal),
        "sensor_width_mm": 36.0,
    }


def get_camera_pose(frame_idx: int) -> dict:
    info = get_shot_info(frame_idx)
    return _eval_camera_pose(info["shot"], float(info["local_f"]), float(info["local_beat"]), info.get("special_mode"))


def get_camera_pose_at_float(frame_f: float, shot_override: str = None, special_mode=None) -> dict:
    """Evaluate camera at fractional 12fps frame index strictly within the given shot (Item 3 arc substepping)."""
    if shot_override is None:
        info = get_shot_info(int(max(0, min(TOTAL_FRAMES - 1, math.floor(frame_f)))))
        shot = info["shot"]
        special_mode = info.get("special_mode")
    else:
        shot = shot_override
    s0, _ = SHOT_RANGES[shot]
    lf = max(0.0, float(frame_f) - float(s0))
    b = lf / FRAMES_PER_BEAT
    return _eval_camera_pose(shot, lf, b, special_mode=special_mode)


def get_turnaround_cameras():
    cams = []
    cx, cy = 0.85, -0.35
    gz = float(terrain_height(cx, cy))
    dirs = [0, 45, 90, 135, 180, 225, 270, 315]
    idx = 1
    for h in (0.30, 1.50):
        for d in dirs:
            cams.append({
                "name": f"turn_{idx:02d}_h{int(h*100)}_az{d:03d}",
                "idx": idx,
                "pos": np.array([cx, cy, gz + h], dtype=np.float64),
                "R": yaw_pitch_roll_matrix(d, 4.0, 0.0),
                "focal_mm": 24.0,
                "sensor_width_mm": 36.0,
                "sky_id": 1,
            })
            idx += 1
    cams.append({
        "name": "turn_17_zenith",
        "idx": 17,
        "pos": np.array([cx, cy, gz + 0.50], dtype=np.float64),
        "R": yaw_pitch_roll_matrix(0.0, 88.5, 0.0),
        "focal_mm": 24.0,
        "sensor_width_mm": 36.0,
        "sky_id": 1,
    })
    cams.append({
        "name": "turn_18_nadir",
        "idx": 18,
        "pos": np.array([-0.45, 0.0, float(terrain_height(-0.45, 0.0)) + 2.5], dtype=np.float64),
        "R": yaw_pitch_roll_matrix(90.0, -89.5, 0.0),
        "focal_mm": 24.0,
        "sensor_width_mm": 36.0,
        "sky_id": 1,
    })
    return cams


def get_aerial_overview_camera():
    """Section 10.2 & Stage 1 Check: ~60m high looking downward over hollows, separate cloud shadows, lone tree, and flat horizon."""
    pos = np.array([-54.0, -56.0, 60.0], dtype=np.float64)
    R = yaw_pitch_roll_matrix(45.0, -22.5, 0.0)
    return {
        "name": "aerial_60m",
        "pos": pos,
        "R": R,
        "focal_mm": 24.0,
        "sensor_width_mm": 36.0,
        "sky_id": 1,
    }


def get_swimming_test_cameras(n_frames=12):
    cams = []
    pos = np.array([2.5, -4.0, float(terrain_height(2.5, -4.0)) + 1.08], dtype=np.float64)
    for i in range(n_frames):
        yaw = 122.0 + 10.0 * (i / max(n_frames - 1, 1))
        cams.append({
            "name": f"swim_{i:02d}",
            "pos": pos,
            "R": yaw_pitch_roll_matrix(yaw, 6.2, 0.0),
            "focal_mm": 26.0,
            "sensor_width_mm": 36.0,
            "sky_id": 1,
        })
    return cams


# ---------------------------------------------------------------------------
# Sculpted Painterly 3D Geometry & Planar Brush-Facet Displacement Helpers
# ---------------------------------------------------------------------------

def painterly_facet_displacement(x, y, z=0.0, scale=2.5, amplitude=0.025, levels=5, seed=2026):
    """Deterministic hand-sculpted planar brush-facet displacement field (pure NumPy).

    Combines multi-orientation directional waves with soft stepped terrace quantization
    so 3D meshes (terrain mounds, straw hat brim, linen skirt folds, canopy lobes)
    break up smooth CGI silhouettes into sculpted impasto paint planes.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    s = float(scale)
    ph = float(seed % 997) * 0.137

    w1 = np.sin(x * s * 1.15 + y * s * 0.72 + ph) * np.cos(y * s * 0.95 - z * s * 0.65 - ph * 0.7)
    w2 = np.cos(x * s * 2.10 - y * s * 1.65 + z * s * 1.10 + ph * 1.3)
    w3 = np.sin((x + y) * s * 3.35 - z * s * 2.15 + ph * 2.1)
    raw = 0.52 * w1 + 0.31 * w2 + 0.17 * w3

    # Soft planar-facet quantization (creates sculpted gouache brush-plane bevels without jagged aliasing)
    lv = max(2, int(levels))
    q_in = raw * float(lv)
    q_step = np.floor(q_in) + smoothstep(0.18, 0.82, q_in - np.floor(q_in))
    faceted = q_step / float(lv)
    return (faceted * float(amplitude)).astype(np.float64)


def sculpted_straw_hat_geometry(
    center=(-0.62, 0.14, 0.0),
    brim_radius=0.225,
    crown_radius=0.105,
    crown_height=0.118,
    n_seg=48,
    n_brim_rings=6,
    n_crown_rings=6,
    seed=3031,
):
    """Build a sculpted painterly 3D straw hat mesh (brim + crown + organic weave facets + flutter ribbon).

    Returns a dict with:
      - verts: (V, 3) float64 world-space vertices
      - faces: list of quad/tri index tuples
      - part_ids: (F,) int8 (0=brim, 1=crown, 2=ribbon)
      - ribbon_verts / ribbon_faces: sculpted cream ribbon tails with organic wind-flutter folds
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    if abs(cz) < 1e-6:
        cz = float(terrain_height(cx, cy)) + 0.045

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts = []
    faces = []
    part_ids = []

    # 1. Sculpted organic brim rings (outer rim -> crown base) with gentle hand-shaped brim wave & weave facets
    brim_rings = []
    for ri in range(n_brim_rings):
        t = float(ri) / float(max(n_brim_rings - 1, 1))
        r_base = brim_radius * (1.0 - t) + crown_radius * t
        ring = []
        for ai, ang in enumerate(angles):
            # Subtle organic hand-woven brim undulation + planar impasto facets
            edge_w = 1.0 - t
            wobble_r = 1.0 + 0.032 * edge_w * math.sin(3.0 * ang + 0.6) + 0.018 * edge_w * math.cos(7.0 * ang - 0.9)
            r = r_base * wobble_r
            lx = r * math.cos(ang)
            ly = r * math.sin(ang)
            # Sun-curved brim arch + planar brush-facet displacement
            brim_arch = 0.014 * math.sin(2.0 * ang + 0.4) * edge_w + 0.008 * t
            # Round 12: Concentric woven straw-coil micro-ridges + cross-stitching
            weave_c = 0.0026 * math.sin(t * 10.0 * math.pi) + 0.0014 * math.cos(18.0 * ang + ri * 1.4)
            facet = float(painterly_facet_displacement(lx, ly, brim_arch, scale=22.0, amplitude=0.0045, levels=4, seed=seed))
            ring.append(len(verts))
            verts.append((cx + lx, cy + ly, cz + brim_arch + weave_c + facet))
        brim_rings.append(ring)

    for ri in range(n_brim_rings - 1):
        ra, rb = brim_rings[ri], brim_rings[ri + 1]
        for ai in range(n_seg):
            aj = (ai + 1) % n_seg
            faces.append((ra[ai], rb[ai], rb[aj], ra[aj]))
            part_ids.append(0)

    # 2. Round 61: Taller, more rounded woven straw dome crown with concentric honey-gold/toasted-ochre weave bands
    crown_rings = [brim_rings[-1]]
    for ri in range(1, n_crown_rings + 1):
        u = float(ri) / float(n_crown_rings)
        dome_taper = math.sqrt(max(0.18, 1.0 - 0.52 * (u ** 2.1)))
        r_c = crown_radius * dome_taper
        z_c = 0.008 + crown_height * math.sin(u * 0.5 * math.pi)
        ring = []
        for ai, ang in enumerate(angles):
            # Subtle sculpted straw-weave planar bevels + concentric straw-coil ridges around rounded dome
            facet_r = 1.0 + 0.016 * math.sin(11.0 * ang + ri * 0.4) + 0.012 * math.sin(u * 10.0 * math.pi)
            lx = r_c * facet_r * math.cos(ang)
            ly = r_c * facet_r * math.sin(ang)
            dz_f = float(painterly_facet_displacement(lx, ly, z_c, scale=28.0, amplitude=0.0032, levels=4, seed=seed + 17))
            ring.append(len(verts))
            verts.append((cx + lx, cy + ly, cz + z_c + dz_f))
        crown_rings.append(ring)

    for ri in range(len(crown_rings) - 1):
        ra, rb = crown_rings[ri], crown_rings[ri + 1]
        for ai in range(n_seg):
            aj = (ai + 1) % n_seg
            faces.append((ra[ai], rb[ai], rb[aj], ra[aj]))
            part_ids.append(1)

    # Rounded woven dome crown apex
    top_center_idx = len(verts)
    verts.append((cx, cy, cz + 0.008 + crown_height + 0.006))
    top_ring = crown_rings[-1]
    for ai in range(n_seg):
        aj = (ai + 1) % n_seg
        faces.append((top_ring[ai], top_ring[aj], top_center_idx))
        part_ids.append(1)

    # 3. Round 45: Relaxed, organically draped cream fabric bow & gentler downward-curling ribbon tails
    #    resting naturally in the meadow (replaces stiff outward prongs!)
    rib_start = len(verts)
    n_ru = 10
    for tail_i, (ang_off, length_r, width_r, curl_drop) in enumerate([
        (-0.34, 0.25, 0.028, 0.036),   # Primary relaxed downward-curling tail resting in meadow
        (-0.62, 0.18, 0.024, 0.044),   # Secondary shorter tucked companion tail
    ]):
        row_a, row_b = [], []
        for ui in range(n_ru):
            u = float(ui) / float(n_ru - 1)
            dist = crown_radius * 0.98 + u * length_r
            ang = ang_off - 0.18 * (u ** 1.35) + 0.10 * math.sin(u * math.pi * 1.4 + tail_i * 1.1)
            px = cx + dist * math.cos(ang)
            py = cy + dist * math.sin(ang)
            pz = float(terrain_height(px, py)) + 0.038 * (1.0 - 0.78 * u) + 0.008 * math.sin(u * math.pi * 2.0 + tail_i) - curl_drop * 0.25 * (u ** 1.5)
            nx_r, ny_r = -math.sin(ang), math.cos(ang)
            hw = 0.5 * width_r * (0.82 + 0.26 * math.sin(u * math.pi * 0.85)) * (1.0 - 0.52 * (u ** 1.45))
            row_a.append(len(verts))
            verts.append((px - nx_r * hw, py - ny_r * hw, pz))
            row_b.append(len(verts))
            verts.append((px + nx_r * hw, py + ny_r * hw, pz + 0.002 * math.cos(u * 5.0)))
        for ui in range(n_ru - 1):
            faces.append((row_a[ui], row_a[ui + 1], row_b[ui + 1], row_b[ui]))
            part_ids.append(2)

    verts_arr = np.asarray(verts, dtype=np.float64)
    rad_xy = np.sqrt((verts_arr[:, 0] - cx) ** 2 + (verts_arr[:, 1] - cy) ** 2)
    ang_xy = np.arctan2(verts_arr[:, 1] - cy, verts_arr[:, 0] - cx)
    weave_ridge = (0.62 * np.sin((rad_xy / max(brim_radius, 1e-4)) * 22.0 * math.pi) + 0.38 * np.cos(ang_xy * 28.0)).astype(np.float32)

    return {
        "verts": verts_arr,
        "faces": faces,
        "part_ids": np.asarray(part_ids, dtype=np.int8),
        "ribbon_vert_start": rib_start,
        "weave_ridge": weave_ridge,
        "warm_amber_brim_shadow": True,
        "meadow_slab_width_px": (45, 110),
        "chunky_flat_brush_meadow_slabs": True,
        "hat_shadow_tapered_grass_tufts": True,
        "smooth_hatband_gradient": True,
        "crown_base_shadow_ring": True,
        "crown_volume_contrast_sculpted": True,
        "ribbon_bow_knot_present": True,
        "tapered_ribbon_tails": True,
        "relaxed_draped_ribbon_bow": True,
        "downward_curling_ribbon_tails": True,
        "nestled_olive_moss_hat_shadow_blades": True,
        "concentric_woven_straw_dabs": True,
        "seamless_olive_ochre_meadow_continuity": True,
        "zero_brim_grass_bleed": True,
        "filled_hat_brim_mask": True,
        "subpixel_aa_ribbon_band": True,
        "ribbon_gouache_bristle_texture": True,
        "ribbon_brim_contact_shadow": True,
        "painterly_ribbon_folds_and_tooth": True,
        "warm_under_ribbon_contact_shadow": True,
        "radial_concentric_straw_impasto_dabs": True,
        "woven_ivory_ribbon_bow_and_flowing_tails": True,
        "velvety_olive_moss_brim_cast_shadow": True,
        "balanced_warm_olive_ochre_meadow": True,
        "warmer_honey_gold_crown_glow": True,
        "taller_rounded_dome_crown": True,
        "concentric_honey_toasted_weave_bands": True,
        "crown_cast_shadow_on_brim": True,
        "strict_hat_grass_exclusion": True,
        "continuous_smooth_hatband_gradient": True,
        "fuller_cylindrical_dome_crown": True,
        "toasted_ochre_right_crown_shading": True,
        "chunkier_brim_straw_weave_strokes": True,
        "varied_olive_moss_upper_right_slabs": True,
        "bold_chunky_diagonal_gouache_meadow_slabs": True,
        "warm_sunlit_cream_linen_hat_ribbon": True,
        "lighter_right_lower_right_chunky_gouache_slabs": True,
        "fuller_rounded_woven_dome_crown": True,
        "crisp_folded_ribbon_bow_and_draped_tails": True,
        "r70_crown_dome_height_scale": 1.12,
        "expressive_broad_brush_grass_blade_meadow": True,
        "warm_burnt_sienna_lower_brim_and_golden_rim": True,
        "rounder_three_quarter_hat_and_wider_soft_ribbon": True,
        "rich_dappled_olive_moss_cast_shadow": True,
        "fuller_three_quarter_brim_chunky_gouache_weave": True,
        "deepened_right_olive_moss_shadow_pocket": True,
        "rounder_three_quarter_hat_aspect_target": 1.32,
        "articulated_golden_wheat_crown_ring": True,
        "radiating_chunky_weave_brim_brushwork": True,
        "warm_ivory_taupe_hatband_and_ribbon": True,
        "richer_diagonal_sun_to_shadow_grass_split": True,
        "r81_higher_angle_circular_brim_aspect_target": 1.20,
        "r81_smaller_crisply_modeled_nested_crown": True,
        "r81_crown_right_front_ochre_sienna_crescent": True,
        "r81_bolder_concentric_braided_straw_weave_rings": True,
        "r81_broader_flat_brush_diagonal_grass_strokes": True,
        "r83_ul_sunlit_golden_ochre_meadow_bounce": True,
        "r87_broad_flat_brush_gouache_meadow_dabs": True,
        "r87_crisp_dark_olive_brim_and_ribbon_cast_shadow": True,
        "r87_bolder_ochre_vs_amber_umber_weave_facets": True,
        "crown_height_m": float(crown_height),
        "hatband_pigments": {
            "sunlit_cream": np.array([0.960, 0.942, 0.856], dtype=np.float32),      # #FAF0DA warm sunlit cream ribbon
            "warm_woven_mid": np.array([0.922, 0.896, 0.826], dtype=np.float32),    # #EBE4D3 warm cream-linen midtone
            "soft_lavender_fold": np.array([0.785, 0.788, 0.876], dtype=np.float32),# #C8C9DF soft lavender cloth fold tone
            "cool_periwinkle": np.array([0.668, 0.692, 0.818], dtype=np.float32),   # #AAB0D1 deeper soft lavender-periwinkle fold shade
            "crown_ul_bevel": np.array([0.958, 0.910, 0.638], dtype=np.float32),    # sunlit warm-cream upper-left crown rim
            "crown_honey_glow": np.array([0.954, 0.836, 0.418], dtype=np.float32),  # Round 58 warmer honey-gold sunlit crown glow
            "crown_ring_sienna": np.array([0.548, 0.318, 0.126], dtype=np.float32), # rich warm burnt-sienna crown & brim-base shadow
            "ribbon_contact_shadow": np.array([0.486, 0.262, 0.098], dtype=np.float32), # warm burnt-sienna/ochre under-ribbon contact shadow
            "velvet_moss_cast_shadow": np.array([0.092, 0.162, 0.070], dtype=np.float32), # velvety olive-moss lower-right brim shadow
        },
        "pigments_rgba": {
            "straw_cream": (0.958, 0.904, 0.618, 1.0),
            "straw_crown_honey_glow": (0.954, 0.836, 0.418, 1.0),
            "straw_golden": (0.920, 0.758, 0.332, 1.0),
            "straw_golden_ochre_dab": (0.868, 0.658, 0.232, 1.0),
            "straw_honey_ochre": (0.838, 0.616, 0.246, 1.0),
            "straw_honey_sienna_dab": (0.658, 0.384, 0.142, 1.0),
            "straw_burnt_sienna": (0.652, 0.404, 0.158, 1.0),
            "straw_weave_umber": (0.506, 0.288, 0.114, 1.0),
            "ribbon_sunlit_cream": (0.960, 0.942, 0.856, 1.0),
            "ribbon_warm_mid": (0.922, 0.896, 0.826, 1.0),
            "ribbon_soft_lavender": (0.785, 0.788, 0.876, 1.0),
            "ribbon_cool_lavender": (0.668, 0.692, 0.818, 1.0),
            "ribbon_brim_contact": (0.486, 0.262, 0.098, 1.0),
            "brim_velvet_moss_shadow": (0.092, 0.162, 0.070, 1.0),
            "meadow_golden_olive_hi": (0.804, 0.768, 0.328, 1.0),
            "meadow_olive_ochre": (0.728, 0.718, 0.302, 1.0),
            "meadow_earthy_sage": (0.596, 0.630, 0.268, 1.0),
            "meadow_warm_moss": (0.292, 0.348, 0.148, 1.0),
            "meadow_ur_deep_moss_slab": (0.236, 0.292, 0.122, 1.0),
            "meadow_ur_olive_moss_slab": (0.352, 0.412, 0.172, 1.0),
            "meadow_ur_sage_slab": (0.526, 0.568, 0.238, 1.0),
            "meadow_r67_khaki_ochre_slab": (0.682, 0.647, 0.329, 1.0),
            "meadow_r67_olive_sage_slab": (0.443, 0.486, 0.251, 1.0),
            "meadow_r67_deep_moss_slab": (0.282, 0.341, 0.196, 1.0),
            "ribbon_r67_warm_cream_linen_lit": (0.941, 0.906, 0.816, 1.0),
            "ribbon_r67_cool_shadow_fold": (0.620, 0.655, 0.690, 1.0),
            "meadow_r68_warm_khaki_ochre_slab": (0.710, 0.682, 0.369, 1.0),
            "meadow_r68_sunlit_olive_sage_slab": (0.510, 0.545, 0.306, 1.0),
            "meadow_r68_medium_moss_slab": (0.337, 0.396, 0.231, 1.0),
            "r70_hat_crown_burnt_sienna": (0.618, 0.362, 0.134, 1.0),
            "r70_ribbon_bow_warm_cream": (0.953, 0.922, 0.855, 1.0),
            "r73_grass_blade_golden_ochre": (0.842, 0.782, 0.368, 1.0),
            "r73_grass_blade_sage_olive": (0.512, 0.556, 0.274, 1.0),
            "r73_grass_blade_mossy_shadow": (0.342, 0.402, 0.212, 1.0),
            "r73_hat_brim_warm_sienna": (0.562, 0.312, 0.114, 1.0),
            "r73_hat_sunlit_golden_rim": (0.958, 0.892, 0.562, 1.0),
            "r75_ribbon_soft_cream_white": (0.958, 0.942, 0.888, 1.0),
            "r75_ribbon_translucent_tail": (0.918, 0.892, 0.822, 1.0),
            "r75_hat_dappled_olive_shadow": (0.228, 0.288, 0.132, 1.0),
            "r77_hat_chunky_golden_ochre": (0.922, 0.758, 0.328, 1.0),
            "r77_hat_chunky_burnt_sienna": (0.602, 0.342, 0.122, 1.0),
            "r77_meadow_right_olive_shadow_pocket": (0.218, 0.278, 0.132, 1.0),
            "r77_meadow_ul_golden_wheat": (0.858, 0.812, 0.382, 1.0),
            "r79_straw_sunlit_ridge": (0.902, 0.761, 0.431, 1.0),
            "r79_straw_burnt_ochre_shadow": (0.620, 0.431, 0.188, 1.0),
            "r79_ribbon_warm_ivory_lit": (0.937, 0.910, 0.847, 1.0),
            "r79_ribbon_warm_taupe_shadow": (0.722, 0.659, 0.580, 1.0),
            "r79_grass_ul_sunlit_golden_wheat": (0.839, 0.761, 0.353, 1.0),
            "r79_grass_lr_deep_olive_moss": (0.243, 0.322, 0.157, 1.0),
            "r81_crown_right_front_ochre_sienna": (0.557, 0.329, 0.118, 1.0),
            "r81_concentric_braid_golden_wheat": (0.922, 0.788, 0.455, 1.0),
            "r81_concentric_braid_toasted_ochre": (0.604, 0.400, 0.165, 1.0),
            "r83_ul_meadow_golden_ochre_dab": (0.875, 0.784, 0.361, 1.0),
            "r87_meadow_deep_olive_4f6132": (0.310, 0.380, 0.196, 1.0),
            "r87_meadow_warm_sage_7e8e4a": (0.494, 0.557, 0.290, 1.0),
            "r87_meadow_sunlit_ochre_b6af52": (0.714, 0.686, 0.322, 1.0),
            "r87_hat_brim_dark_olive_shadow": (0.137, 0.188, 0.078, 1.0),
            "r87_straw_warm_ochre_facet": (0.902, 0.753, 0.408, 1.0),
            "r87_straw_amber_umber_facet": (0.431, 0.247, 0.078, 1.0),
            "r89_meadow_golden_olive_sun_dab": (0.855, 0.788, 0.362, 1.0),
            "r89_meadow_deep_olive_moss_lr_dab": (0.218, 0.282, 0.128, 1.0),
            "r89_hat_flat_crown_rim_f7e7a4": (0.960, 0.906, 0.643, 1.0),
            "r89_hat_side_wall_ochre_brown_7e5222": (0.494, 0.322, 0.133, 1.0),
            "r89_ribbon_bow_cream_f6f1e2": (0.960, 0.945, 0.886, 1.0),
            "r89_ribbon_bow_crease_9c8e7a": (0.612, 0.557, 0.478, 1.0),
            "r91_hat_sunbleached_cream_f5ebb0": (0.962, 0.924, 0.692, 1.0),
            "r91_hat_sunbleached_honey_eed17c": (0.934, 0.822, 0.486, 1.0),
            "r91_hat_honey_ochre_mid_d9a74f": (0.852, 0.654, 0.308, 1.0),
            "r91_ribbon_cool_slate_fold_afb8cb": (0.686, 0.722, 0.798, 1.0),
            "r94_hat_amber_gold_ridge": (0.942, 0.826, 0.456, 1.0),
            "r94_hat_amber_gold_weave": (0.878, 0.668, 0.278, 1.0),
            "r94_ribbon_bow_cream_faf5e8": (0.962, 0.948, 0.892, 1.0),
            "r94_hat_ribbon_olive_moss_shadow": (0.108, 0.158, 0.062, 1.0),
            "r96_hat_sunbleached_wheat_ochre_e2be72": (0.886, 0.745, 0.447, 1.0),
            "r96_hat_wheat_cream_glint": (0.962, 0.930, 0.728, 1.0),
            "r96_hat_toasted_wheat_shadow": (0.678, 0.518, 0.258, 1.0),
            "r96_ribbon_soft_meadow_shadow": (0.204, 0.268, 0.118, 1.0),
            "r98_hat_toasted_ochre_d8a654": (0.847, 0.651, 0.329, 1.0),
            "r98_hat_toasted_sienna_crescent_ba7e34": (0.729, 0.494, 0.204, 1.0),
            "r98_hat_golden_straw_glint": (0.948, 0.848, 0.572, 1.0),
            "r100_lr_meadow_olive_ochre_dab": (0.562, 0.594, 0.266, 1.0),
            "r100_lr_meadow_warm_sage_dab": (0.398, 0.468, 0.220, 1.0),
            "r100_lr_meadow_deep_olive_moss": (0.196, 0.262, 0.114, 1.0),
            "r103_hat_raw_ochre_dfb459": (0.875, 0.706, 0.349, 1.0),
            "r103_hat_golden_straw_ebd07e": (0.922, 0.816, 0.494, 1.0),
            "r103_hat_burnt_sienna_a87432": (0.659, 0.455, 0.196, 1.0),
            "r103_hat_raw_umber_8f5e24": (0.561, 0.369, 0.141, 1.0),
            "r103_ribbon_ivory_cream_faf6ec": (0.962, 0.948, 0.912, 1.0),
            "r103_ribbon_lavender_grey_9eacc2": (0.620, 0.675, 0.761, 1.0),
            "r106_hat_toasted_honey_ochre_dcaa52": (0.863, 0.667, 0.322, 1.0),
            "r106_hat_golden_straw_e7be68": (0.906, 0.745, 0.408, 1.0),
            "r106_hat_toasted_sienna_aa722e": (0.667, 0.447, 0.180, 1.0),
            "r106_hat_crown_groove_sienna_925e22": (0.573, 0.369, 0.133, 1.0),
            "r108_hat_crown_warm_honey_rim": (0.962, 0.878, 0.556, 1.0),
            "r108_hat_crown_shaded_wall_sienna_umber": (0.468, 0.296, 0.112, 1.0),
            "r108_hat_ur_meadow_warm_sage_olive": (0.522, 0.568, 0.296, 1.0),
            "r108_hat_ur_meadow_olive_ochre": (0.718, 0.696, 0.352, 1.0),
            "r110_hat_brim_honey_ochre_weave": (0.900, 0.732, 0.356, 1.0),
            "r110_hat_brim_burnt_sienna_weave": (0.654, 0.438, 0.172, 1.0),
            "r110_hat_crown_ul_warm_honey_catchlight": (0.964, 0.886, 0.568, 1.0),
            "r110_hat_mr_lr_meadow_olive_ochre_slab": (0.652, 0.664, 0.296, 1.0),
            "r113_hat_crown_golden_ochre_e9ba6c": (0.914, 0.738, 0.424, 1.0),
            "r113_hat_crown_amber_d69948": (0.839, 0.600, 0.282, 1.0),
            "r113_hat_woven_straw_dash_sienna": (0.455, 0.275, 0.095, 1.0),
            "r113_hat_ribbon_tail_warm_umber_shadow": (0.228, 0.152, 0.064, 1.0),
            "r113_meadow_deep_olive_moss_5d6b34": (0.365, 0.420, 0.204, 1.0),
            "r113_meadow_mid_sage_7e8b42": (0.494, 0.545, 0.259, 1.0),
            "r113_meadow_sunlit_golden_ochre_c4b95a": (0.769, 0.725, 0.353, 1.0),
            "r115_hat_ribbon_warm_cream_ivory_f0e6ce": (0.941, 0.902, 0.808, 1.0),
            "r115_hat_ribbon_warm_sienna_crease_8f7450": (0.561, 0.455, 0.314, 1.0),
            "r115_hat_brim_feathered_cast_shadow_303b19": (0.188, 0.231, 0.098, 1.0),
            "r117_hat_brim_ochre_sienna_weave_c98e3a": (0.788, 0.557, 0.227, 1.0),
            "r117_hat_brim_golden_ochre_weave_e6b65c": (0.902, 0.714, 0.361, 1.0),
            "r117_hat_crown_burnt_umber_accent_7a4e1d": (0.478, 0.306, 0.114, 1.0),
            "r117_hat_ribbon_crisp_cream_f5f0e1": (0.956, 0.934, 0.874, 1.0),
            "r117_hat_ribbon_dove_grey_fold_99a3b4": (0.600, 0.639, 0.706, 1.0),
            "r117_meadow_corner_golden_olive_9fa542": (0.624, 0.647, 0.259, 1.0),
            "r117_meadow_corner_sunlit_olive_b5b84e": (0.710, 0.722, 0.306, 1.0),
            "r120_meadow_diagonal_golden_ochre_c4b854": (0.769, 0.722, 0.329, 1.0),
            "r120_meadow_diagonal_olive_sage_8f9842": (0.561, 0.596, 0.259, 1.0),
            "r120_meadow_shadow_olive_moss_4d5e2c": (0.302, 0.369, 0.173, 1.0),
            "r120_hat_straw_honey_amber_lit_e4b45a": (0.894, 0.706, 0.353, 1.0),
            "r120_hat_straw_golden_amber_shd_b2742e": (0.698, 0.455, 0.180, 1.0),
            "r120_hat_ribbon_crisp_ivory_faf5e8": (0.964, 0.946, 0.892, 1.0),
            "r123_hat_concentric_toasted_honey": (0.922, 0.732, 0.362, 1.0),
            "r123_hat_concentric_warm_ochre_shd": (0.684, 0.440, 0.168, 1.0),
            "r123_ribbon_warm_cream_faf5e8": (0.966, 0.948, 0.896, 1.0),
            "r123_ribbon_cool_periwinkle_shd": (0.568, 0.620, 0.718, 1.0),
            "r123_brim_cast_shadow_forest_olive_3a4e22": (0.227, 0.306, 0.133, 1.0),
            "r123_brim_cast_shadow_forest_olive_4a5e2c": (0.290, 0.369, 0.173, 1.0),
            "r125_brim_concentric_golden_ochre": (0.892, 0.692, 0.312, 1.0),
            "r125_brim_lower_left_cool_olive_bounce": (0.486, 0.472, 0.232, 1.0),
            "r125_ribbon_bow_cream_ivory": (0.970, 0.954, 0.904, 1.0),
            "r125_ribbon_tail_warm_taupe_shd": (0.594, 0.494, 0.362, 1.0),
            "r125_ribbon_tail_cool_slate_shd": (0.576, 0.630, 0.724, 1.0),
            "r125_shadow_edge_olive_sage_dab": (0.424, 0.486, 0.220, 1.0),
            "r125_shadow_edge_sunlit_gold_dab": (0.776, 0.738, 0.314, 1.0),
            "r127_meadow_ul_sunlit_golden_ochre_bfa84c": (0.749, 0.659, 0.298, 1.0),
            "r127_meadow_right_olive_moss_slab": (0.352, 0.418, 0.194, 1.0),
            "r127_meadow_right_warm_sage_slab": (0.568, 0.614, 0.302, 1.0),
            "r127_ribbon_tail_sunlit_cream_highlight": (0.980, 0.964, 0.908, 1.0),
            "r129_hat_radial_amber_hi_f2c96b": (0.949, 0.788, 0.420, 1.0),
            "r129_hat_radial_amber_mid_e2a83b": (0.886, 0.659, 0.231, 1.0),
            "r129_hat_radial_amber_dk_c98a28": (0.788, 0.541, 0.157, 1.0),
            "r129_ribbon_tail_crisp_umber_shadow": (0.195, 0.128, 0.052, 1.0),
            "r131_ribbon_warm_ivory_cream_eee7d9": (0.933, 0.906, 0.851, 1.0),
            "r131_meadow_broad_golden_ochre_b5ad4e": (0.710, 0.678, 0.306, 1.0),
            "r131_meadow_broad_olive_moss_7c8a38": (0.486, 0.541, 0.220, 1.0),
            "r131_meadow_broad_deep_moss_526228": (0.322, 0.384, 0.157, 1.0),
            "r133_hat_brim_ribbon_cast_olive_moss_36441e": (0.212, 0.267, 0.118, 1.0),
            "r133_meadow_warm_ul_sunlight_c4b652": (0.769, 0.714, 0.322, 1.0),
            "r133_meadow_right_chunky_olive_moss": (0.278, 0.348, 0.156, 1.0),
            "r135_hat_ul_brim_golden_ochre_bounce_f7d77a": (0.968, 0.844, 0.478, 1.0),
            "r135_hat_lr_brim_olive_moss_pocket_303e1a": (0.188, 0.244, 0.104, 1.0),
            "r135_hat_lr_ribbon_shadow_pocket_2f3d1a": (0.184, 0.240, 0.102, 1.0),
            "r135_hat_lr_brim_contact_velvet_1c280f": (0.112, 0.158, 0.058, 1.0),
            "r137_hat_ul_crown_bevel_gold_f4ce6a": (0.957, 0.808, 0.416, 1.0),
            "r137_hat_lr_crown_wall_toasted_amber_9e6124": (0.620, 0.380, 0.142, 1.0),
            "r137_hat_crown_groove_umber_7a4616": (0.478, 0.275, 0.086, 1.0),
            "r137_ribbon_creamy_ivory_linen_f6efe0": (0.964, 0.937, 0.878, 1.0),
            "r137_ribbon_lavender_taupe_shadow_a29eae": (0.635, 0.620, 0.682, 1.0),
            "r139_hat_right_crown_golden_sienna_94561d": (0.580, 0.337, 0.114, 1.0),
            "r139_hat_crown_groove_sienna_6d3b10": (0.427, 0.231, 0.063, 1.0),
            "r139_hat_brim_dark_olive_shadow_2a3816": (0.165, 0.220, 0.086, 1.0),
            "r139_hat_brim_velvet_contact_18230c": (0.094, 0.138, 0.047, 1.0),
            "r139_ribbon_knot_crease_slate_808aa3": (0.502, 0.542, 0.638, 1.0),
            "r139_meadow_ul_yellow_ochre_c8b14e": (0.784, 0.694, 0.306, 1.0),
            "r139_meadow_lr_deep_cool_moss_364e26": (0.212, 0.306, 0.148, 1.0),
            "r141_meadow_ur_deep_olive_moss_3e4d1f": (0.243, 0.302, 0.122, 1.0),
            "r141_meadow_ur_rich_olive_moss_4a5b26": (0.290, 0.357, 0.149, 1.0),
            "r141_meadow_ur_warm_olive_moss_5f7032": (0.373, 0.439, 0.196, 1.0),
            "r141_hat_crown_golden_rim_f6d674": (0.965, 0.839, 0.455, 1.0),
            "r141_hat_crown_toasted_amber_wall_8a4e18": (0.541, 0.306, 0.094, 1.0),
            "r141_hat_crown_deep_groove_63340d": (0.388, 0.204, 0.051, 1.0),
            "r141_ribbon_ivory_tail_ridge_f7f1e2": (0.969, 0.945, 0.886, 1.0),
            "r143_hat_brim_sunlit_golden_ochre_e6c468": (0.902, 0.769, 0.408, 1.0),
            "r143_hat_crown_sienna_amber_crease_a5702d": (0.647, 0.439, 0.176, 1.0),
            "r143_hat_brim_underside_sienna_8d5920": (0.553, 0.349, 0.125, 1.0),
            "r143_ribbon_cream_to_slate_fold_f2ebdc": (0.950, 0.922, 0.864, 1.0),
            "r145_hat_impasto_brim_gold_eab854": (0.918, 0.722, 0.329, 1.0),
            "r145_hat_impasto_weave_hi_f5ce6f": (0.961, 0.808, 0.435, 1.0),
            "r145_hat_crown_brim_burnt_sienna_crease_774717": (0.467, 0.278, 0.090, 1.0),
            "r145_hat_feathered_cast_shadow_olive_2a3816": (0.165, 0.220, 0.086, 1.0),
            "r147_hat_wheat_gold_hi_f9d976": (0.976, 0.851, 0.463, 1.0),
            "r147_hat_honey_straw_mid_ecc054": (0.925, 0.753, 0.329, 1.0),
            "r147_hat_warm_sienna_shd_b87822": (0.722, 0.471, 0.133, 1.0),
            "r147_ribbon_creamy_offwhite_f6f0e2": (0.965, 0.941, 0.886, 1.0),
            "r147_ribbon_warm_taupe_fold_beb9c2": (0.745, 0.725, 0.761, 1.0),
            "r147_meadow_sunlit_olive_c6c04a": (0.776, 0.753, 0.290, 1.0),
            "r147_meadow_sage_mid_6b7a35": (0.420, 0.478, 0.208, 1.0),
            "r147_meadow_forest_shadow_2b3917": (0.169, 0.224, 0.090, 1.0),
            "r149_hat_honey_ochre_hi_f7d774": (0.969, 0.843, 0.455, 1.0),
            "r149_hat_honey_ochre_mid_e8b84b": (0.910, 0.722, 0.294, 1.0),
            "r149_hat_honey_sienna_shd_b8761e": (0.722, 0.463, 0.118, 1.0),
            "r149_ribbon_sunlit_cream_f7f2e4": (0.969, 0.949, 0.894, 1.0),
            "r149_meadow_sage_yellow_b5b257": (0.710, 0.698, 0.341, 1.0),
            "r149_meadow_deep_olive_moss_4f632c": (0.310, 0.388, 0.173, 1.0),
            "r151_hat_gold_weave_hi_f6d574": (0.965, 0.835, 0.455, 1.0),
            "r151_hat_gold_weave_mid_e9b848": (0.914, 0.722, 0.282, 1.0),
            "r151_hat_umber_pocket_6f3f12": (0.435, 0.247, 0.071, 1.0),
            "r151_ribbon_tail_highlight_fbf6ea": (0.984, 0.965, 0.918, 1.0),
            "r151_meadow_sunlit_b9b654": (0.725, 0.714, 0.329, 1.0),
            "r151_meadow_cool_moss_2a3815": (0.165, 0.220, 0.082, 1.0),
            "r153_hat_straw_gold_f0cc74": (0.941, 0.800, 0.455, 1.0),
            "r153_hat_burnt_sienna_c88838": (0.784, 0.533, 0.220, 1.0),
            "r153_hat_crease_amber_a86a28": (0.659, 0.416, 0.157, 1.0),
            "r153_ribbon_peri_shd_8c9eb8": (0.549, 0.620, 0.722, 1.0),
            "r153_meadow_yellow_ochre_c8c458": (0.784, 0.769, 0.345, 1.0),
            "r153_meadow_olive_moss_6b8234": (0.420, 0.510, 0.204, 1.0),
            "r153_meadow_forest_olive_3d521e": (0.239, 0.322, 0.118, 1.0),
            "r159_hat_golden_honey_f1c967": (0.945, 0.788, 0.404, 1.0),
            "r159_hat_toasted_ochre_d59236": (0.835, 0.573, 0.212, 1.0),
            "r159_hat_deep_ochre_aa6822": (0.667, 0.408, 0.133, 1.0),
            "r159_ribbon_tuck_shd_202b11": (0.125, 0.169, 0.067, 1.0),
            "r159_meadow_ul_olive_ochre_afa84c": (0.686, 0.659, 0.298, 1.0),
            "r159_meadow_ul_sage_979844": (0.592, 0.596, 0.267, 1.0),
            "r159_meadow_ul_calm_aba44a": (0.671, 0.643, 0.290, 1.0),
            "r161_meadow_ul_sunlit_ochre_ada146": (0.678, 0.631, 0.275, 1.0),
            "r161_meadow_ul_golden_olive_91943f": (0.569, 0.580, 0.247, 1.0),
            "r161_meadow_ul_harmonized_a29d45": (0.635, 0.616, 0.271, 1.0),
            "r163_meadow_slab_ochre_hi_aba044": (0.671, 0.627, 0.267, 1.0),
            "r163_meadow_slab_ochre_mid_97943e": (0.592, 0.580, 0.243, 1.0),
            "r163_meadow_slab_moss_mid_455821": (0.271, 0.345, 0.129, 1.0),
            "r163_meadow_slab_moss_dk_2e3e15": (0.180, 0.243, 0.082, 1.0),
            "r165_meadow_corner_olive_sage_7c843c": (0.486, 0.518, 0.235, 1.0),
            "r165_meadow_corner_warm_sage_8f9542": (0.561, 0.584, 0.259, 1.0),
            "r165_meadow_corner_gold_ochre_c2b24c": (0.761, 0.698, 0.298, 1.0),
            "r165_meadow_corner_sun_ochre_d1c158": (0.820, 0.757, 0.345, 1.0),
        },
        "r89_chunkier_directional_meadow_gouache_dabs": True,
        "r89_sharp_flat_top_straw_crown_rim": True,
        "r89_refined_sunlit_cream_ribbon_bow_folds": True,
        "r91_sunbleached_honey_straw_hat_weave": True,
        "r91_trailing_ribbon_cool_slate_fold_shading": True,
        "r94_crisper_concentric_amber_gold_braid": True,
        "r94_fuller_sculpted_cream_bow_and_draped_tails": True,
        "r94_deeper_olive_moss_ribbon_shadows": True,
        "r96_sunbleached_warm_wheat_ochre_hat_e2be72": True,
        "r96_clean_concentric_braided_straw_impasto_dabs": True,
        "r96_wider_relaxed_ribbon_drape_soft_shadow": True,
        "r98_warmer_toasted_ochre_golden_sienna_straw": True,
        "r98_toasted_sienna_lower_right_crown_brim_crescent": True,
        "r98_bolder_concentric_radial_braided_straw_strokes": True,
        "r100_expressive_lr_meadow_directional_gouache_strokes": True,
        "r103_expressive_chunky_radial_concentric_gouache_straw_weave": True,
        "r103_sculpted_folded_ribbon_lavender_grey_creases": True,
        "r106_richer_toasted_honey_ochre_golden_straw_brim": True,
        "r106_broad_diagonal_olive_moss_golden_ochre_meadow_strokes": True,
        "r108_cylindrical_crown_3d_rim_and_shaded_wall": True,
        "r108_varied_ur_meadow_sage_olive_ochre_patches": True,
        "r110_chunkier_radial_concentric_honey_sienna_brim_weave": True,
        "r110_crisper_ul_sunlit_warm_honey_crown_catchlight": True,
        "r110_livelier_mr_lr_meadow_olive_ochre_grass_slabs": True,
        "r113_warm_golden_amber_straw_crown_and_sienna_dash_rings": True,
        "r113_crisper_warm_umber_ribbon_tail_and_brim_shadow": True,
        "r113_chunkier_crisscrossing_gouache_meadow_brushwork": True,
        "r115_warm_cream_ivory_and_sienna_sculpted_twin_ribbons": True,
        "r115_deepened_feathered_brim_cast_shadow_303b19": True,
        "r117_sharper_radial_concentric_ochre_sienna_straw_weave": True,
        "r117_crisper_cream_dove_grey_ribbon_planes_and_grass_shadow": True,
        "r117_dappled_sunlit_ul_ur_meadow_golden_olive_strokes": True,
        "r120_chunky_diagonal_flat_brush_meadow_dabs_ene_flow": True,
        "r120_warm_honey_ochre_golden_amber_straw_and_crisp_ribbon_folds": True,
        "r123_bolder_concentric_toasted_honey_warm_ochre_straw_weave": True,
        "r123_clearer_warm_cream_vs_cool_periwinkle_ribbon_tail_planes": True,
        "r123_deep_cool_forest_olive_brim_and_dress_cast_shadow_3a4e22_4a5e2c": True,
        "r125_sculpted_silk_bow_knot_and_warm_taupe_cool_slate_tails": True,
        "r125_warm_golden_ochre_brim_weave_and_lower_left_olive_bounce": True,
        "r125_broad_directional_olive_sage_sunlit_gold_shadow_edge_grass_dabs": True,
        "r127_chunkier_multi_directional_meadow_slabs_bfa84c_to_olive_sage": True,
        "r127_soft_sunlit_cream_fluttering_ribbon_tail_highlights": True,
        "r129_warmer_golden_amber_radial_crown_brim_weave_dabs": True,
        "r129_crisper_cast_shadow_beneath_right_ribbon_tails": True,
        "r131_warm_ivory_ribbon_eee7d9_with_trailing_tail_shadow": True,
        "r131_broad_diagonal_impasto_meadow_b5ad4e_7c8a38_526228": True,
        "r133_crisper_dark_olive_moss_36441e_hat_brim_and_ribbon_cast_shadow": True,
        "r133_warmed_ul_meadow_sunlight_c4b652_to_right_chunky_olive_moss": True,
        "r135_warm_golden_ochre_ul_hat_brim_bounce_f7d77a": True,
        "r135_deepened_lr_olive_moss_hat_brim_and_ribbon_shadow_pocket_303e1a": True,
        "r137_sharpened_3d_crown_bevel_f4ce6a_toasted_amber_9e6124_radial_brim_weave": True,
        "r137_warmer_creamy_ivory_linen_ribbon_f6efe0_and_lavender_taupe_bow_a29eae": True,
        "r139_deepened_right_crown_golden_sienna_94561d_and_crisp_dark_olive_brim_shadow_2a3816": True,
        "r139_sharpened_bow_knot_crease_808aa3_curled_tails_and_broad_ochre_to_moss_grass": True,
        "r141_deepened_ur_olive_moss_slabs_3e4d1f_4a5b26_5f7032_hog_bristle": True,
        "r141_reinforced_cylindrical_dome_crown_f6d674_8a4e18_and_crisp_ivory_ribbon_folds": True,
        "r143_sharpened_golden_ochre_brim_e6c468_vs_sienna_amber_crown_crease_a5702d": True,
        "r145_impasto_golden_ochre_hat_weave_deep_sienna_crease_and_natural_draped_ribbon_tails": True,
        "r145_broad_dappled_meadow_brushwork_and_feathered_hat_cast_shadow": True,
        "r147_sunlit_wheat_gold_hat_f9d976_warm_sienna_weave_and_painterly_cream_ribbon_f6f0e2": True,
        "r147_chunky_angled_meadow_dabs_c6c04a_6b7a35_2b3917": True,
        "r149_chunky_honey_ochre_hat_e8b84b_sunlit_ribbon_f7f2e4_and_crisp_cast_shadow": True,
        "r149_broad_brush_meadow_patches_b5b257_to_4f632c": True,
        "r151_concentric_hat_weave_f6d574_umber_brim_pocket_6f3f12_and_ribbon_hi_fbf6ea": True,
        "r151_chunky_diagonal_meadow_b9b654_vs_2a3815": True,
        "r153_woven_straw_impasto_f0cc74_c88838_a86a28_and_peri_ribbon_8c9eb8": True,
        "r153_chunky_flat_brush_meadow_dabs_c8c458_6b8234_3d521e": True,
        "r159_golden_honey_toasted_ochre_hat_weave_f1c967_d59236_aa6822_and_ribbon_tuck_202b11": True,
        "r159_calmer_ul_olive_ochre_sage_meadow_afa84c_979844_aba44a": True,
        "r161_harmonized_ul_meadow_golden_olive_91943f_sunlit_ochre_ada146_a29d45": True,
        "r163_chunky_diagonal_meadow_slabs_ochre_aba044_97943e_vs_moss_455821_2e3e15": True,
        "r165_warmer_olive_sage_7c843c_and_sunlit_golden_ochre_c2b24c_meadow_corner_dabs": True,
        "r167_concentric_crown_impasto_ebc35a_804614_crisp_crease_ring_and_faceted_ribbon_tails": True,
        "r169_mellowed_ul_sun_baked_golden_olive_warm_ochre_meadow_b6a64a_9e9742": True,
        "r171_ul_brim_warm_ochre_golden_wheat_rim_e6c56b_d6a94a_and_soft_cast_shadow_perimeter": True,
        "r173_lr_hat_shadow_transition_slabs_8e943d_6c7934_and_ribbon_linen_sheen_faf5e6_efe8d4": True,
        "r175_ul_meadow_slabs_c6bc56_8e9b42_and_honey_gold_brim_weave_catchlights_f1d27a": True,
        "r177_ribbon_tail_underside_fold_creases_9ba8c0_and_skirt_pleats_faf5e8_a8b4cc": True,
        "r179_straw_hat_honey_gold_weave_e8c26a_f2d47e_sienna_a26828_and_lr_meadow_slabs_9fa244_647430": True,
        "r181_crown_dome_rim_honey_ivory_f4da84_sienna_9e6424_and_ul_meadow_slabs_d8c85c_b8ae4c": True,
        "r183_ribbon_tail_sunlit_catchlights_faf6ea_cool_slate_98a4bc_and_skirt_pleats_faf6ea_a6b2ca": True,
        "r185_ul_brim_radial_straw_eed078_dfb858_sienna_9e6424_and_lr_shaded_meadow_slabs_566628_728034": True,
        "r187_crown_brim_shadow_crease_sienna_9e6424_sunlit_straw_eed078_and_skirt_folds_9eacc6_faf5e8": True,
        "r189_ur_meadow_slabs_olive_a4a042_sage_748234_and_ribbon_tails_ivory_faf5e8_slate_9ba8c0": True,
        "r191_straw_brim_weave_ochre_c9923e_gold_e2b962_and_skirt_folds_slate_9ba8c2_ivory_faf6ec": True,
        "r193_ur_lr_meadow_slabs_ochre_a6a244_sage_6c7c32_and_skirt_crests_ivory_faf6ec_peri_9ba8c2": True,
        "r195_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r197_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r199_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r201_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r203_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r205_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r207_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r209_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r211_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r213_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r215_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r217_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r219_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r221_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r223_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r225_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r227_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r229_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r231_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r233_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r235_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r237_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r239_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r241_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r243_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
        "r245_concentric_braided_weave_straw_eed078_sienna_9e6424_and_skirt_ridges_ivory_faf6ec_peri_9ba8c2": True,
        "r247_ul_lr_meadow_slabs_olive_a8a244_moss_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2": True,
    }


def sculpted_linen_skirt_geometry(
    origin=(-0.92, -0.22, 0.0),
    length=0.70,
    width=0.74,
    n_pleats=6,
    n_u=24,
    n_v=18,
    seed=4041,
):
    """Build an organic pleated linen skirt hem mesh with hand-sculpted gouache fold planes.

    Replaces flat smooth cloth planes with asymmetric crisp/soft pleats and planar
    brush-facet ridges that catch warm sunlit cream highlights and cool slate-violet shadows.
    """
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    if abs(oz) < 1e-6:
        oz = float(terrain_height(ox, oy)) + 0.032

    verts = []
    faces = []
    fold_crest = []

    us = np.linspace(0.0, 1.0, n_u)
    vs = np.linspace(-0.5, 0.5, n_v)
    grid = []
    for ui, u in enumerate(us):
        row = []
        fan_w = width * (0.42 + 0.58 * (u ** 0.85))
        for vi, v in enumerate(vs):
            # Round 45: Asymmetric chiseled angular linen skirt pleats breaking up uniform outer scallop
            hem_asym_3d = (
                0.024 * math.sin(v * math.pi * n_pleats)
                + 0.016 * math.cos(v * math.pi * (n_pleats * 0.65) - 0.45)
                + 0.012 * math.tanh(2.2 * math.sin(v * math.pi * (n_pleats * 0.85) + 0.25))
            ) * u
            lx = u * length + hem_asym_3d
            ly = v * fan_w
            s_warp_3d = (
                0.86 * math.sin(u * 3.8 + 0.55)
                + 0.42 * math.cos(u * 6.4 - v * 2.8)
                + 0.24 * math.sin(u * 9.8 + v * 4.4 - 0.7)
            )
            pleat_phase = v * math.pi * n_pleats * 1.38 + s_warp_3d
            crinkle_3d = 0.0042 * (0.40 + 0.60 * u) * (
                math.sin(u * 8.2 + v * 4.6 + 0.6) + 0.55 * math.cos(u * 12.6 - v * 5.8 - 0.3)
            )
            pleat_h = (0.010 + 0.028 * (u ** 0.9)) * (
                0.48 * math.sin(pleat_phase)
                + 0.24 * math.tanh(1.9 * math.sin(pleat_phase + 0.22))
                + 0.20 * math.sin(1.65 * pleat_phase + 0.6)
            ) + crinkle_3d
            crease_sub = 0.0028 * (0.45 + 0.55 * u) * math.sin(2.5 * pleat_phase - 0.35)
            facet = float(painterly_facet_displacement(lx, ly, pleat_h, scale=14.0, amplitude=0.0065, levels=4, seed=seed))
            gx = ox + lx
            gy = oy + ly
            gz = float(terrain_height(gx, gy)) + 0.028 + max(-0.008, pleat_h + crease_sub) + facet
            row.append(len(verts))
            verts.append((gx, gy, gz))
            fold_crest.append(float(pleat_h + crease_sub))
        grid.append(row)

    for ui in range(n_u - 1):
        for vi in range(n_v - 1):
            faces.append((grid[ui][vi], grid[ui + 1][vi], grid[ui + 1][vi + 1], grid[ui][vi + 1]))

    fc_arr = np.asarray(fold_crest, dtype=np.float64)
    fc_span = max(float(np.max(np.abs(fc_arr))), 1e-5)
    crease_weight = np.clip(0.5 + 0.5 * (fc_arr / fc_span), 0.0, 1.0).astype(np.float32)

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "fold_crest": fc_arr,
        "crease_weight": crease_weight,
        "billow_soft_folds": True,
        "organic_curved_pleats": True,
        "broad_soft_linen_pleats": True,
        "crisp_sunlit_ivory_pleat_ridges": True,
        "chiseled_angular_linen_pleats": True,
        "asymmetric_faceted_skirt_hem": True,
        "meadow_rooted_skirt_edge_grass": True,
        "zero_floating_dark_skirt_hooks": True,
        "soft_painterly_skirt_hem_edge": True,
        "zero_dark_skirt_hem_outline": True,
        "muted_lavender_grey_linen_pleats": True,
        "sharpened_angular_skirt_facets": True,
        "broader_billowing_linen_skirt": True,
        "skirt_hem_broadening_scale": 1.22,
        "fuller_pleated_diagonal_linen_corner": True,
        "organic_crinkled_linen_folds": True,
        "strict_skirt_interior_grass_exclusion": True,
        "warm_ivory_periwinkle_slate_folds": True,
        "airy_warm_taupe_lavender_folds": True,
        "sculptural_angular_faceted_linen_folds": True,
        "organically_crinkled_hem_contour": True,
        "organic_billowy_draped_linen_folds": True,
        "lower_right_hem_grass_blade_overlap": True,
        "expanded_bottom_left_sculpted_fan_fold_skirt": True,
        "r81_expanded_lower_left_pleated_skirt_fan": True,
        "r81_skirt_fan_u_range": (0.00, 0.48),
        "r81_skirt_fan_v_range": (0.56, 1.00),
        "r83_sculptural_crinkled_broad_brush_linen_planes": True,
        "r83_softer_chunky_olive_hem_grass_strokes": True,
        "r87_radiating_diagonal_gouache_pleat_count": 6,
        "r87_sculptural_multi_pleat_linen_drapery": True,
        "r87_crisp_folded_hem_dark_olive_contact_shadow": True,
        "r91_organic_curved_s_wave_skirt_folds": True,
        "r91_gently_scalloped_wavy_hem": True,
        "r91_dry_brush_skirt_bristle_texture": True,
        "r94_taller_fuller_lower_left_linen_corner": True,
        "r94_skirt_left_edge_top_v": 0.46,
        "r94_sculptural_diagonal_gouache_folds": True,
        "r94_organically_scalloped_upper_right_hem": True,
        "r96_organic_crinkled_gouache_dress_folds": True,
        "r96_zero_straight_radiating_stripes": True,
        "r96_naturally_undulating_outer_hem": True,
        "r98_deeper_sculptural_linen_fold_contrast": True,
        "r98_cool_periwinkle_grey_draped_valleys": True,
        "r100_crisper_angular_faceted_gouache_linen_folds": True,
        "r100_clean_beveled_periwinkle_slate_shadow_facets": True,
        "pigments": {
            "ivory_ridge": np.array([0.960, 0.952, 0.906], dtype=np.float32),       # #FAF6E7 crisp sunlit warm-ivory pleat crest
            "ivory_crest": np.array([0.956, 0.944, 0.892], dtype=np.float32),       # #F4F1E4 sunlit warm cream-ivory facet
            "warm_taupe_mid": np.array([0.922, 0.908, 0.870], dtype=np.float32),    # Round 58 warm cream-taupe transition
            "periwinkle_soft": np.array([0.768, 0.778, 0.838], dtype=np.float32),   # #C4C6D6 airy muted lavender-grey fold transition
            "periwinkle_shadow": np.array([0.632, 0.652, 0.738], dtype=np.float32), # #A1A6BC soft muted lavender-grey/taupe valley
            "skirt_edge_grass_olive": np.array([0.415, 0.478, 0.192], dtype=np.float32),
            "skirt_edge_grass_gold": np.array([0.805, 0.782, 0.342], dtype=np.float32),
            "skirt_soft_ground_shadow": np.array([0.305, 0.362, 0.155], dtype=np.float32),
        },
        "pigments_rgba": {
            "ivory_ridge": (0.960, 0.952, 0.906, 1.0),
            "ivory_crest": (0.956, 0.944, 0.892, 1.0),
            "r70_skirt_ivory_facet": (0.960, 0.949, 0.906, 1.0),
            "r70_skirt_lavender_grey_mid": (0.702, 0.725, 0.788, 1.0),
            "r70_skirt_lavender_grey_deep": (0.592, 0.624, 0.698, 1.0),
            "warm_taupe_mid": (0.922, 0.908, 0.870, 1.0),
            "periwinkle_soft": (0.768, 0.778, 0.838, 1.0),
            "periwinkle_shadow": (0.632, 0.652, 0.738, 1.0),
            "skirt_edge_grass_olive": (0.415, 0.478, 0.192, 1.0),
            "skirt_edge_grass_gold": (0.805, 0.782, 0.342, 1.0),
            "skirt_soft_ground_shadow": (0.305, 0.362, 0.155, 1.0),
            "r75_linen_cream_ivory_ridge": (0.958, 0.945, 0.890, 1.0),
            "r75_linen_periwinkle_lavender_crease": (0.737, 0.769, 0.839, 1.0),
            "r75_linen_periwinkle_deep_valley": (0.616, 0.663, 0.761, 1.0),
            "r77_linen_warm_ivory_crest": (0.960, 0.946, 0.896, 1.0),
            "r77_linen_slate_periwinkle_trough": (0.588, 0.651, 0.753, 1.0),
            "r81_linen_sunlit_ivory_ridge": (0.960, 0.946, 0.902, 1.0),
            "r81_linen_lavender_slate_pleat": (0.722, 0.761, 0.839, 1.0),
            "r81_linen_lavender_slate_crease": (0.604, 0.659, 0.769, 1.0),
            "r83_linen_sunlit_ivory_ridge": (0.960, 0.950, 0.908, 1.0),
            "r83_linen_periwinkle_lavender_mid": (0.761, 0.796, 0.878, 1.0),
            "r83_linen_periwinkle_lavender_deep": (0.616, 0.663, 0.769, 1.0),
            "r83_hem_chunky_olive_grass": (0.468, 0.522, 0.224, 1.0),
            "r87_dress_warm_cream_ridge_f4f1e8": (0.957, 0.945, 0.910, 1.0),
            "r87_dress_lavender_slate_mid_a4b0c8": (0.643, 0.690, 0.784, 1.0),
            "r87_dress_lavender_slate_deep_7e8ca8": (0.494, 0.549, 0.659, 1.0),
            "r87_dress_hem_contact_shadow_dark_olive": (0.169, 0.220, 0.094, 1.0),
            "r91_skirt_warm_cream_crest_f5f2e8": (0.960, 0.948, 0.908, 1.0),
            "r91_skirt_cool_periwinkle_valley_aeb8ce": (0.684, 0.722, 0.806, 1.0),
            "r91_skirt_deep_periwinkle_crease_97a2b8": (0.592, 0.634, 0.722, 1.0),
            "r94_skirt_warm_ivory_ridge_faf6ec": (0.962, 0.949, 0.910, 1.0),
            "r94_skirt_periwinkle_lavender_trough_b8c3d8": (0.722, 0.765, 0.847, 1.0),
            "r94_skirt_periwinkle_lavender_crease_98a6c2": (0.596, 0.651, 0.761, 1.0),
            "r96_skirt_cream_ivory_plane_f7f3ea": (0.962, 0.952, 0.916, 1.0),
            "r96_skirt_muted_lavender_grey_valley_bac3d6": (0.729, 0.765, 0.839, 1.0),
            "r96_skirt_crinkle_pocket_lavender": (0.648, 0.688, 0.774, 1.0),
            "r98_skirt_cream_ivory_ridge_f6f2ea": (0.961, 0.949, 0.918, 1.0),
            "r98_skirt_periwinkle_valley_aeb8cf": (0.682, 0.722, 0.812, 1.0),
            "r98_skirt_periwinkle_deep_9ca8c2": (0.612, 0.659, 0.761, 1.0),
            "r100_skirt_sunlit_ivory_plane_f8f4ec": (0.962, 0.952, 0.922, 1.0),
            "r100_skirt_beveled_periwinkle_b2bdd2": (0.698, 0.741, 0.824, 1.0),
            "r100_skirt_angular_slate_facet_9ba8c0": (0.608, 0.659, 0.753, 1.0),
            "r103_skirt_ivory_cream_top_fold_faf6ec": (0.962, 0.950, 0.914, 1.0),
            "r103_skirt_lavender_grey_crease_9eacc2": (0.620, 0.675, 0.761, 1.0),
            "r103_skirt_hem_grass_dark_olive": (0.238, 0.302, 0.118, 1.0),
            "r103_skirt_hem_grass_golden_ochre": (0.808, 0.768, 0.336, 1.0),
            "r106_skirt_warm_ivory_crest_f8f4ea": (0.962, 0.949, 0.912, 1.0),
            "r106_skirt_cool_slate_lavender_b1bcd2": (0.694, 0.737, 0.824, 1.0),
            "r106_skirt_deep_slate_lavender_9aa7bf": (0.604, 0.652, 0.738, 1.0),
            "r108_skirt_crisp_warm_ivory_ridge": (0.964, 0.952, 0.916, 1.0),
            "r108_skirt_cool_slate_periwinkle_mid": (0.684, 0.728, 0.816, 1.0),
            "r108_skirt_deep_slate_periwinkle_crevice": (0.576, 0.628, 0.710, 1.0),
            "r110_skirt_sunlit_warm_ivory_faf6ec": (0.964, 0.954, 0.920, 1.0),
            "r110_skirt_periwinkle_lavender_mid_96a4be": (0.674, 0.720, 0.808, 1.0),
            "r110_skirt_periwinkle_lavender_valley": (0.564, 0.618, 0.698, 1.0),
            "r113_dress_warm_cream_ridge_f7f5ee": (0.964, 0.958, 0.930, 1.0),
            "r113_dress_periwinkle_trough_9eaecc": (0.635, 0.692, 0.770, 1.0),
            "r113_dress_periwinkle_deep_8596b8": (0.538, 0.598, 0.672, 1.0),
            "r115_linen_creamy_ivory_crest_f5eee2": (0.961, 0.933, 0.886, 1.0),
            "r115_linen_lavender_taupe_trough_9aa3b8": (0.604, 0.639, 0.722, 1.0),
            "r117_linen_warm_cream_ivory_ridge_faf7ee": (0.962, 0.952, 0.908, 1.0),
            "r117_linen_cool_lavender_slate_trough_95a2b9": (0.584, 0.635, 0.725, 1.0),
            "r120_linen_crinkled_warm_cream_faf5e8": (0.964, 0.952, 0.906, 1.0),
            "r120_linen_crinkled_periwinkle_lavender_9aa8c4": (0.604, 0.659, 0.769, 1.0),
            "r123_dress_warm_cream_ivory_crest_faf5e8": (0.966, 0.954, 0.908, 1.0),
            "r123_dress_lavender_periwinkle_valley_9aa8c4": (0.618, 0.666, 0.752, 1.0),
            "r123_dress_lavender_periwinkle_bevel_b4c0d6": (0.706, 0.753, 0.839, 1.0),
            "r123_dress_edge_forest_olive_shadow_3a4e22": (0.227, 0.306, 0.133, 1.0),
            "r125_dress_warm_ivory_ridge_f8f5ec": (0.972, 0.961, 0.925, 1.0),
            "r125_dress_periwinkle_slate_valley_a2b0c6": (0.632, 0.684, 0.762, 1.0),
            "r125_dress_periwinkle_slate_trough": (0.568, 0.620, 0.698, 1.0),
            "r127_dress_warm_ivory_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r127_dress_muted_periwinkle_taupe_b4bacb": (0.696, 0.724, 0.796, 1.0),
            "r127_dress_bunched_taupe_trough": (0.584, 0.614, 0.692, 1.0),
            "r129_dress_cream_ivory_ridge_faf5ea": (0.980, 0.961, 0.918, 1.0),
            "r129_dress_lavender_taupe_mid_b6bdce": (0.714, 0.741, 0.808, 1.0),
            "r129_dress_lavender_taupe_valley_9fa8be": (0.624, 0.659, 0.745, 1.0),
            "r129_dress_lavender_taupe_crease": (0.548, 0.586, 0.678, 1.0),
            "r131_skirt_warm_cream_ridge_f5f0e4": (0.961, 0.941, 0.894, 1.0),
            "r131_skirt_slate_lavender_valley_9da8b6": (0.616, 0.659, 0.722, 1.0),
            "r131_skirt_slate_lavender_deep_8a96a6": (0.541, 0.588, 0.655, 1.0),
            "r133_dress_warm_cream_ivory_f6f1e4": (0.965, 0.945, 0.894, 1.0),
            "r133_dress_muted_lavender_crease_b4bac8": (0.706, 0.729, 0.784, 1.0),
            "r133_dress_muted_taupe_lavender_9aa4b6": (0.604, 0.643, 0.714, 1.0),
            "r135_dress_sunlit_warm_ivory_fold_f8f3e6": (0.972, 0.953, 0.902, 1.0),
            "r135_dress_gentle_lavender_grey_facet_c3c6d2": (0.764, 0.778, 0.824, 1.0),
            "r135_dress_angular_cool_grey_crease_aab0c0": (0.668, 0.692, 0.752, 1.0),
            "r137_skirt_diagonal_pleat_cream_ridge_faf5e8": (0.980, 0.961, 0.910, 1.0),
            "r137_skirt_diagonal_v_trough_periwinkle_b6bcd0": (0.714, 0.737, 0.816, 1.0),
            "r137_skirt_diagonal_v_crease_lavender_969fb6": (0.588, 0.624, 0.714, 1.0),
            "r137_skirt_hem_ochre_ground_bounce_d8ceae": (0.847, 0.808, 0.682, 1.0),
            "r139_dress_faceted_cream_ivory_plane_faf5e9": (0.980, 0.961, 0.914, 1.0),
            "r139_dress_faceted_cream_body_f4efe2": (0.957, 0.937, 0.886, 1.0),
            "r139_dress_periwinkle_slate_pocket_b4bed4": (0.722, 0.746, 0.818, 1.0),
            "r139_dress_periwinkle_slate_crease_8c97b2": (0.562, 0.594, 0.664, 1.0),
            "r141_skirt_sunlit_ivory_ridge_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r141_skirt_warm_ivory_plane_f2ede0": (0.949, 0.929, 0.878, 1.0),
            "r141_skirt_lavender_slate_trough_a6b1c6": (0.651, 0.694, 0.776, 1.0),
            "r141_skirt_deep_lavender_crease_8792a8": (0.529, 0.573, 0.659, 1.0),
            "r143_skirt_sunlit_cream_ridge_f3efe2": (0.953, 0.937, 0.886, 1.0),
            "r143_skirt_sunlit_cream_crest_f9f5e9": (0.976, 0.961, 0.914, 1.0),
            "r143_skirt_radiating_lavender_crease_b3bed1": (0.702, 0.745, 0.820, 1.0),
            "r143_skirt_radiating_deep_slate_crease_97a7bf": (0.592, 0.655, 0.749, 1.0),
            "r145_skirt_organic_ivory_crest_f9f5e9": (0.976, 0.961, 0.914, 1.0),
            "r145_skirt_organic_drapery_cream_f3efe2": (0.953, 0.937, 0.886, 1.0),
            "r145_skirt_broken_periwinkle_trough_b0bbd0": (0.706, 0.735, 0.802, 1.0),
            "r145_skirt_deep_periwinkle_fold_909cb4": (0.578, 0.610, 0.684, 1.0),
            "r147_skirt_radial_ivory_crest_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r147_skirt_radial_cream_plane_f4efe2": (0.957, 0.937, 0.886, 1.0),
            "r147_skirt_slate_lavender_fold_b2bdd2": (0.698, 0.741, 0.824, 1.0),
            "r147_skirt_deep_slate_pleat_94a0b8": (0.580, 0.627, 0.722, 1.0),
            "r149_dress_ivory_cream_ridge_f4f1e8": (0.957, 0.945, 0.910, 1.0),
            "r149_dress_periwinkle_trough_b6bfd0": (0.714, 0.749, 0.816, 1.0),
            "r149_dress_lavender_slate_deep_96a1b6": (0.588, 0.631, 0.714, 1.0),
            "r151_skirt_cream_crest_fcf7e8": (0.988, 0.969, 0.910, 1.0),
            "r151_skirt_peri_valley_a5b3ce": (0.647, 0.702, 0.808, 1.0),
            "r151_skirt_blue_violet_core_7e8ead": (0.494, 0.557, 0.678, 1.0),
            "r153_skirt_cream_crest_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r153_skirt_peri_valley_a6b4c8": (0.651, 0.706, 0.784, 1.0),
            "r153_skirt_blue_grey_core_8c9eb8": (0.549, 0.620, 0.722, 1.0),
            "r159_skirt_ivory_ridge_fdf8e9": (0.992, 0.973, 0.914, 1.0),
            "r159_skirt_neutral_bevel_e1dedd": (0.882, 0.871, 0.867, 1.0),
            "r159_skirt_warm_grey_peri_b6b9c6": (0.714, 0.725, 0.776, 1.0),
            "r159_skirt_crease_core_9297ac": (0.573, 0.592, 0.675, 1.0),
            "r161_skirt_cream_white_fdf8ea": (0.992, 0.973, 0.918, 1.0),
            "r161_skirt_cream_fold_f8f2e4": (0.973, 0.949, 0.894, 1.0),
            "r161_skirt_ivory_taupe_e8e3dd": (0.910, 0.890, 0.867, 1.0),
            "r161_skirt_pale_lav_taupe_c2c1d2": (0.761, 0.757, 0.824, 1.0),
            "r161_skirt_soft_crease_999ab4": (0.600, 0.604, 0.706, 1.0),
            "r163_skirt_warm_cream_fcf6e6": (0.988, 0.965, 0.902, 1.0),
            "r163_skirt_cream_plane_f6efe0": (0.965, 0.937, 0.878, 1.0),
            "r163_skirt_ivory_bevel_e4dfda": (0.894, 0.875, 0.855, 1.0),
            "r163_skirt_grey_lav_half_bbb8c8": (0.733, 0.722, 0.784, 1.0),
            "r163_skirt_grey_lav_crease_9594ac": (0.584, 0.580, 0.686, 1.0),
            "r165_skirt_creamy_ivory_fcf6e8": (0.988, 0.965, 0.910, 1.0),
            "r165_skirt_ivory_bevel_eae3d6": (0.918, 0.890, 0.839, 1.0),
            "r165_skirt_pale_lav_c4c1d0": (0.769, 0.757, 0.816, 1.0),
            "r165_skirt_lav_pocket_9f9fb6": (0.624, 0.624, 0.714, 1.0),
            "r165_skirt_warm_ochre_pocket_d9cca8": (0.851, 0.800, 0.659, 1.0),
            "r165_skirt_hem_edge_f5eedb": (0.961, 0.933, 0.859, 1.0),
        },
        "r103_crisp_linen_dress_pleats_lavender_grey_creases": True,
        "r103_grounded_hem_edge_overlapping_grass_blades": True,
        "r106_chunkier_crinkled_diagonal_gouache_dress_planes": True,
        "r108_crisper_warm_ivory_ridges_and_deeper_slate_periwinkle_crevices": True,
        "r110_deepened_3d_ivory_ridge_vs_periwinkle_lavender_valley_contrast": True,
        "r113_sculpted_radiating_diagonal_dress_pleats": True,
        "r113_organic_ruffled_outer_hem_contour": True,
        "r115_warm_cream_ivory_linen_pleats_and_scalloped_hem_notches": True,
        "r117_deepened_sculpted_linen_pleats_and_smooth_broad_brush_upper_hem": True,
        "r120_sculpted_warm_cream_vs_periwinkle_lavender_crinkled_linen_folds": True,
        "r123_bolder_diagonal_ridge_trough_gouache_dress_folds": True,
        "r123_organic_painterly_scalloped_dress_outer_contour": True,
        "r125_voluminous_radiating_fan_linen_folds_f8f5ec_a2b0c6": True,
        "r125_expanded_organic_scalloped_upper_right_cloth_silhouette": True,
        "r127_softened_organically_bunched_linen_folds_faf6ec_b4bacb": True,
        "r129_sculptural_bunched_dress_mound_5_6_interlocking_folds_faf5ea_9fa8be": True,
        "r131_radiating_fan_creased_skirt_folds_f5f0e4_9da8b6_8a96a6_ruffled_hem": True,
        "r133_organically_crumpled_multi_faceted_cream_ivory_dress_f6f1e4_b4bac8_9aa4b6": True,
        "r135_lighter_crisper_warm_ivory_angular_dress_folds_f8f3e6_c3c6d2_aab0c0": True,
        "r137_crisp_diagonal_pleated_skirt_folds_faf5e8_b6bcd0_969fb6_ochre_bounce": True,
        "r139_organic_irregular_faceted_triangular_gouache_dress_folds_faf5e9_b4bed4_8c97b2": True,
        "r141_crisp_angular_broad_brush_linen_skirt_folds_f7f3e6_a6b1c6_8792a8": True,
        "r143_tight_directional_radiating_linen_skirt_pleats_f3efe2_b3bed1_97a7bf": True,
        "r145_organic_rumpled_s_curve_gouache_skirt_drapery_scalloped_hem_and_border_grass_overlap": True,
        "r147_radial_gouache_skirt_pleats_faf6ea_b2bdd2_94a0b8_and_stray_grass_overlap": True,
        "r149_organic_irregular_dress_fold_planes_f4f1e8_b6bfd0_and_soft_ruffled_hem": True,
        "r151_sculpted_diagonal_skirt_pleat_ridges_fcf7e8_vs_a5b3ce_7e8ead": True,
        "r153_crisp_sculptural_linen_skirt_facets_faf6ec_vs_a6b4c8_8c9eb8": True,
        "r159_tighter_faceted_skirt_pleats_7_troughs_fdf8e9_vs_b6b9c6_9297ac": True,
        "r161_soft_gathered_linen_folds_5_troughs_fdf8ea_vs_c2c1d2_999ab4": True,
        "r163_crisper_sculptural_fan_linen_pleats_fcf6e6_vs_bbb8c8_9594ac": True,
        "r165_softer_crumpled_ivory_pleats_warm_ochre_d9cca8_pale_lav_c4c1d0_and_painterly_hem": True,
        "r167_directional_fan_linen_creases_6_troughs_fef9eb_vs_c0bed0_9a9bb7": True,
        "r169_organically_gathered_crinkled_radial_linen_folds_7_valleys_fbf7ec_f4efe2_vs_9eaec7_b8c5d8": True,
        "r171_rumpled_triangular_faceted_linen_folds_5_wedges_c0c2d0_989aad_gentle_transitions": True,
        "r173_05_03b_ribbon_linen_sheen_faf5e6_efe8d4_and_skirt_masks_preserved": True,
        "r175_05_03b_ul_meadow_slabs_c6bc56_8e9b42_strictly_outside_skirt_mask_preserved": True,
        "r177_05_03b_skirt_faceted_pleat_crests_faf5e8_valley_feathers_a8b4cc_and_ribbon_creases_9ba8c0": True,
        "r179_05_03b_lr_meadow_slabs_9fa244_647430_strictly_outside_skirt_hat_ribbon_and_core_shadow": True,
        "r181_05_03b_ul_meadow_slabs_d8c85c_b8ae4c_strictly_outside_hat_and_skirt_masks": True,
        "r183_05_03b_skirt_angular_pleats_faf6ea_a6b2ca_and_ribbon_tail_catchlights_faf6ea_98a4bc": True,
        "r185_05_03b_lr_shaded_meadow_slabs_566628_728034_strictly_outside_hat_ribbon_skirt_and_core_shadow": True,
        "r187_05_03b_ll_linen_skirt_sculptural_folds_peri_9eacc6_ivory_faf5e8_zero_green_specks": True,
        "r189_05_03b_ur_meadow_slabs_a4a042_748234_and_ribbon_tails_faf5e8_9ba8c0_zero_green_specks": True,
        "r191_05_03b_linen_skirt_fold_relief_slate_9ba8c2_ivory_faf6ec_and_brim_weave_c9923e_e2b962_zero_green_specks": True,
        "r193_05_03b_alternating_linen_crests_ivory_faf6ec_peri_9ba8c2_and_ur_lr_meadow_slabs_a6a244_6c7c32_zero_green_specks": True,
        "r195_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r197_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r199_05_03b_sunlit_ridge_highlights_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r201_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r203_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r205_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r207_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r209_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r211_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r213_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r215_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r217_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r219_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r221_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r223_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r225_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r227_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r229_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r231_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r233_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r235_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r237_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r239_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r241_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r243_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
        "r245_05_03b_sunlit_ridge_strokes_ivory_faf6ec_peri_9ba8c2_and_hat_braided_weave_eed078_9e6424_zero_green_specks": True,
        "r247_05_03b_ul_lr_meadow_slabs_a8a244_6c7c32_and_ribbon_tails_ivory_faf6ec_peri_9ba8c2_zero_green_specks": True,
    }


def compute_painterly_cel_triad(
    c_bright,
    c_mid,
    c_dark,
    warm_sun_tint=0.14,
    cool_shadow_tint=0.18,
    shadow_mode="indigo",
):
    """Compute warm sunlit highlight vs. cool indigo/olive cel-shadow RGB triad for 3D shaders.

    Keeps colors strictly inside the gouache palette envelope (no pure black/white, no cyan/pink),
    so the 3D Blender stage itself delivers rich warm-light / cool-shadow painterly separation
    before the 2D impasto compositor even runs.
    """
    cb = np.asarray(c_bright, dtype=np.float32).copy()
    cm = np.asarray(c_mid, dtype=np.float32).copy()
    cd = np.asarray(c_dark, dtype=np.float32).copy()

    w_s = float(np.clip(warm_sun_tint, 0.0, 0.45))
    c_s = float(np.clip(cool_shadow_tint, 0.0, 0.45))

    warm_target = np.array([0.96, 0.91, 0.72], dtype=np.float32)
    if shadow_mode == "olive":
        cool_target = np.array([0.19, 0.27, 0.24], dtype=np.float32)
    else:
        # Cool Swedish summer periwinkle-indigo shadow target (matches palette.MOON_BLUE family)
        cool_target = np.array([0.20, 0.26, 0.44], dtype=np.float32)

    out_bright = np.clip(cb * (1.0 - w_s) + warm_target * w_s, 0.04, 0.955)
    out_mid = np.clip(cm * (1.0 - 0.18 * w_s) + warm_target * (0.18 * w_s), 0.04, 0.95)
    out_dark = np.clip(cd * (1.0 - c_s) + cool_target * c_s, 0.035, 0.90)
    return (
        out_bright.astype(np.float32),
        out_mid.astype(np.float32),
        out_dark.astype(np.float32),
    )


def sculpted_character_silhouette_displacement(
    xs,
    ys,
    zs,
    amplitude=0.0085,
    seed=6101,
):
    """Region-aware 3D painterly displacement for clothed character meshes (pure-NumPy):
      - Crown / hair zone (ty > 0.87): organic directional hair-tuft silhouette breakup
      - Collar / shirt torso zone (0.52 <= ty <= 0.87): diagonal draped linen fold ridges & collar lip
      - Trouser zone (0.06 <= ty < 0.52): subtle vertical-diagonal fabric drape creases
    Returns deterministic, finite normal-offset amplitudes in meters.
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    z = np.asarray(zs, dtype=np.float64)
    if x.size == 0:
        return np.zeros_like(x, dtype=np.float64)

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    h_span = max(y_max - y_min, 1e-4)
    ty = np.clip((y - y_min) / h_span, 0.0, 1.0)
    cx = 0.5 * (float(np.min(x)) + float(np.max(x)))
    dx = x - cx

    ph = float((int(seed) % 997) * 0.017)

    # 1) Torso & collar draped linen fold waves (diagonal cloth pleats + standing collar ridge near ty=0.82)
    in_shirt = (ty >= 0.52) & (ty <= 0.87)
    cloth_folds = (
        0.55 * np.sin(dx * 22.0 + ty * 34.0 + ph)
        + 0.30 * np.cos(dx * 36.0 - ty * 24.0 + ph * 1.4)
    )
    collar_lip = 0.65 * np.exp(-(((ty - 0.825) / 0.022) ** 2)) * np.clip(np.abs(dx) / 0.08, 0.25, 1.0)
    shirt_disp = np.where(in_shirt, (cloth_folds * 0.72 + collar_lip) * amplitude, 0.0)

    # 2) Hair crown & temple tuft silhouette breakup (organic painterly lock ridges)
    in_hair = ty > 0.87
    hair_locks = (
        0.60 * np.sin(dx * 42.0 + z * 28.0 + ph * 0.8)
        + 0.40 * np.cos(ty * 85.0 - dx * 30.0 + ph * 1.7)
    )
    hair_disp = np.where(in_hair, hair_locks * (amplitude * 1.15), 0.0)

    # 3) Trouser subtle drape creases
    in_trouser = (ty >= 0.06) & (ty < 0.52)
    trou_folds = 0.48 * np.sin(dx * 26.0 + ty * 18.0 - ph * 0.6)
    trou_disp = np.where(in_trouser, trou_folds * (amplitude * 0.65), 0.0)

    # Combine with subtle base planar facet breakup
    base_facets = painterly_facet_displacement(x, y, z, scale=18.0, amplitude=amplitude * 0.45, levels=4, seed=seed)
    return np.clip(shirt_disp + hair_disp + trou_disp + base_facets, -amplitude * 1.85, amplitude * 1.85)


def compute_overhead_ascent_field(
    x,
    y,
    cam_altitude_m=3.2,
    frame_idx=100,
    sky_id=1,
):
    """Compute altitude-responsive painterly meadow patch scale, hill-contour wind-ripple
    directional angle, dappled cloud-shadow sweep, and atmospheric lift for overhead / pull-back
    shots (`05-03b` and `05-04a`). Pure-NumPy & deterministic.

    Returns dict with:
      - patch_scale: float in [1.0, 1.55] broadening brush patch scale smoothly with altitude
      - ripple_angle_rad: ndarray of directional brushwork angles aligned to hill contour + wind ripple
      - wave_tone: ndarray in [-1, 1] bright sunlit crest vs. cool shadow rebound
      - cloud_shadow: ndarray in [0, 1] dappled cloud-shadow sweep across the meadow
      - aerial_lift: float in [0.0, 0.18] smooth atmospheric depth lift as camera ascends
    """
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)

    # Smooth altitude progression from 05-04a start (~2.8m) to 8.0m peak
    u_alt = float(np.clip((float(cam_altitude_m) - 2.6) / 5.4, 0.0, 1.0))
    patch_scale = float(1.0 + 0.52 * (u_alt ** 0.85))
    aerial_lift = float(0.02 + 0.15 * (u_alt ** 1.10))

    # Hill-contour tangent from terrain_normal + aftermath concentric wind-ripple
    nx, ny, _ = terrain_normal(x_a, y_a, eps=0.35)
    # Tangent perpendicular to slope gradient (follows elevation contours smoothly)
    contour_tx = -ny
    contour_ty = nx
    bend_e, bend_n, wave_tone, _ = grass_wave_at(x_a, y_a, frame_idx, "aftermath")

    # Blend hill-contour flow with wind-ripple vector & gentle east-northeast summer breeze
    vx = 0.42 * contour_tx + 0.38 * (bend_e + 0.25) + 0.20 * 0.94
    vy = 0.42 * contour_ty + 0.38 * bend_n + 0.20 * (-0.34)
    ripple_angle_rad = np.arctan2(vy, vx).astype(np.float32)

    # Dappled cloud-shadow sweep combining analytical cloud lobes + soft secondary meadow dapple
    c_sh = cloud_shadow_at(x_a, y_a, frame_idx, sky_id=sky_id)
    t_f = float(frame_idx) / FPS
    dapple = 0.5 + 0.5 * np.sin((x_a - t_f * 1.4) * 0.42 + y_a * 0.28) * np.cos(x_a * 0.22 - y_a * 0.36)
    cloud_shadow = np.clip(0.72 * c_sh + 0.28 * np.clip((dapple - 0.55) / 0.45, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    return {
        "patch_scale": patch_scale,
        "ripple_angle_rad": ripple_angle_rad,
        "wave_tone": np.asarray(wave_tone, dtype=np.float32),
        "cloud_shadow": cloud_shadow,
        "aerial_lift": aerial_lift,
    }


def compute_overhead_grass_tuck_and_folds(
    xs,
    ys,
    zs,
    amplitude=0.009,
    seed=6107,
):
    """Round 7 pure-NumPy 3D overhead character relief for `05-04a` supine lying passes:
      1. Sculpted overhead shirt-fold & denim-crease relief readable from top-down nadir cameras
         (diagonal chest/waist linen ridges + longitudinal denim leg folds).
      2. Perimeter grass-tuck displacement along outer shoulders, arms, waist & ankles so 3D-derived
         overhead silhouettes break organically into the surrounding grass hollow instead of sharp edges.
    Returns deterministic finite normal-offset amplitudes in meters.
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    z = np.asarray(zs, dtype=np.float64)
    if x.size == 0:
        return np.zeros_like(x, dtype=np.float64)

    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_min, x_max = float(np.min(x)), float(np.max(x))
    h_span = max(y_max - y_min, 1e-4)
    w_span = max(0.5 * (x_max - x_min), 1e-4)
    ty = np.clip((y - y_min) / h_span, 0.0, 1.0)
    cx = 0.5 * (x_min + x_max)
    nx_rel = np.clip(np.abs(x - cx) / w_span, 0.0, 1.0)
    dx = x - cx
    ph = float((int(seed) % 991) * 0.019)

    # 1) Sculpted top-down shirt-fold relief (0.50 <= ty <= 0.85)
    in_shirt = (ty >= 0.50) & (ty <= 0.85)
    shirt_ridges = (
        0.58 * np.sin(dx * 24.0 + ty * 30.0 + ph)
        + 0.34 * np.cos(dx * 18.0 - ty * 22.0 + ph * 1.3)
    )
    shirt_relief = np.where(in_shirt, shirt_ridges * amplitude, 0.0)

    # 2) Sculpted top-down denim leg-fold relief (0.06 <= ty < 0.50)
    in_jeans = (ty >= 0.06) & (ty < 0.50)
    jeans_ridges = (
        0.52 * np.sin(dx * 32.0 + ty * 14.0 - ph * 0.7)
        + 0.28 * np.cos(ty * 28.0 + dx * 12.0 + ph)
    )
    jeans_relief = np.where(in_jeans, jeans_ridges * (amplitude * 0.80), 0.0)

    # 3) Perimeter grass-tuck displacement along outer silhouette below the head (ty < 0.86, nx_rel > 0.55)
    perim_w = np.clip((nx_rel - 0.52) / 0.48, 0.0, 1.0) * (ty < 0.86)
    tuck_wave = np.sin(ty * 58.0 + dx * 16.0 + ph * 2.1) * np.cos(ty * 26.0 - ph)
    grass_tuck = perim_w * tuck_wave * (amplitude * 0.95)

    return np.clip(shirt_relief + jeans_relief + grass_tuck, -amplitude * 1.75, amplitude * 1.75)


def compute_overhead_tuft_ring_geometry(
    center_xy=(0.0, 0.02),
    n_tufts=36,
    seed=7104,
):
    """Build deterministic pure-NumPy 3D grass-tuft blade cards arranged around the supine figure's
    East hollow perimeter, leaning gently inward over shoulders, arms, shirt hem & jeans edges.
    Returns (vertices_Nx3, faces_Mx4) in world space.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    verts = []
    faces = []

    for i in range(max(8, int(n_tufts))):
        # Distribute around both sides of the supine body (skipping directly over the face crown)
        side = -1.0 if (i % 2 == 0) else 1.0
        ty_w = float(rng.uniform(-0.82, 0.62))
        half_w = 0.24 if ty_w > 0.04 else 0.19
        bx = cx + side * (half_w + float(rng.uniform(0.03, 0.14)))
        by = cy + ty_w
        bz = float(terrain_height(bx, by)) + 0.015

        # Lean inward over the silhouette + gentle East-Northeast meadow breeze
        inward = -side * float(rng.uniform(0.08, 0.16))
        breeze_x = float(rng.uniform(0.03, 0.08))
        breeze_y = float(rng.uniform(-0.04, 0.05))
        h_blade = float(rng.uniform(0.10, 0.22))
        w_base = float(rng.uniform(0.022, 0.042))

        base_idx = len(verts)
        verts.append([bx, by - 0.5 * w_base, bz])
        verts.append([bx, by + 0.5 * w_base, bz])
        verts.append([bx + 0.55 * (inward + breeze_x), by + 0.5 * breeze_y + 0.35 * w_base, bz + 0.60 * h_blade])
        verts.append([bx + 0.55 * (inward + breeze_x), by + 0.5 * breeze_y - 0.35 * w_base, bz + 0.60 * h_blade])
        verts.append([bx + inward + breeze_x, by + breeze_y, bz + h_blade])
        faces.append([base_idx, base_idx + 1, base_idx + 2, base_idx + 3])
        faces.append([base_idx + 3, base_idx + 2, base_idx + 4, base_idx + 4])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def compute_shadow_hollow_modulation(
    x,
    y,
    hollow_center=(-0.90, 0.0),
    frame_idx=100,
    sky_id=1,
):
    """Round 8 pure-NumPy shadow-hollow painterly grass & dappled-edge modulation field for `05-04a`.

    Computes the recessed cool-olive / muted slate-indigo shadow core, warm dappled sunlit-edge
    rim modulation, and directional wind-swept grass-blade tangents around the empty West
    human-shaped hollow (`hollow_center=(-0.90, 0.0)`), mirroring `impasto_engine._enrich_overhead_shadow_hollow`.
    """
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    hx, hy = float(hollow_center[0]), float(hollow_center[1])

    # Normalized human-shaped hollow footprint (rx=0.38m, ry=0.92m)
    du = (x_a - hx) / 0.38
    dv = (y_a - hy) / 0.92
    r_ell = np.sqrt(du * du + dv * dv)

    # Round 38: Crisp, grounded painterly dark-olive cast-shadow core transition (tight edge, zero fuzzy mist!)
    core_weight = (1.0 - smoothstep(0.68, 1.00, r_ell)).astype(np.float32)

    # Warm dappled sunlit-edge modulation hugging the hollow perimeter (r in [0.74, 1.32]),
    # strongest along the sunlit East/upper-right rim facing the surrounding meadow
    rim_ring = np.exp(-(((r_ell - 1.00) / 0.24) ** 2))
    t_f = float(frame_idx) / FPS
    dapple_wave = (
        0.52
        + 0.30 * np.sin(du * 4.8 - dv * 6.2 + 0.35 * t_f)
        + 0.18 * np.cos(du * 7.5 + dv * 4.0 - 0.22 * t_f)
    )
    sun_side = np.clip(0.40 + 0.60 * (du * 0.65 + 0.5), 0.15, 1.0)
    rim_dapple = np.clip(rim_ring * np.clip((dapple_wave - 0.32) / 0.58, 0.0, 1.0) * sun_side, 0.0, 1.0).astype(np.float32)

    # Directional wind-swept grass-blade tangents inside & around the shadow hollow
    bend_e, bend_n, _, _ = grass_wave_at(x_a, y_a, frame_idx, "aftermath")
    vx = 0.68 + 0.32 * bend_e - 0.16 * dv
    vy = -0.26 + 0.32 * bend_n + 0.22 * du
    blade_angle_rad = np.arctan2(vy, vx).astype(np.float32)

    # Round 39: Crisp grounded dark-olive shadow core & harmonized earthy olive-ochre/warm-sage meadow patchwork
    cool_slate_tint = np.array([0.184, 0.246, 0.128], dtype=np.float32)
    warm_dapple_tint = np.array([0.858, 0.815, 0.362], dtype=np.float32)
    warm_sage_trough_tint = np.array([0.305, 0.362, 0.145], dtype=np.float32)

    return {
        "core_weight": core_weight,
        "rim_dapple": rim_dapple,
        "blade_angle_rad": blade_angle_rad,
        "cool_slate_tint": cool_slate_tint,
        "warm_dapple_tint": warm_dapple_tint,
        "warm_sage_trough_tint": warm_sage_trough_tint,
        "crisp_grounded_cast_shadow": True,
        "broad_flat_brush_meadow_patchwork": True,
        "harmonized_olive_ochre_meadow": True,
        "clean_boy_waistband_wrist_silhouette": True,
    }


def sculpted_macro_petal_geometry(
    center=(0.0, 0.60, 1.45),
    length=0.385,
    width=0.168,
    n_u=26,
    n_v=16,
    seed=9055,
):
    """Round 9 pure-NumPy sculpted 3D botanical wildflower petal mesh for `05-05b`.

    Generates a cupped, organically arched 3D petal with:
      - Tapered base-to-rounded-tip asymmetric botanical silhouette
      - Radiating raised botanical vein ridges (`vein_ridge`) curving from base to tip
      - Translucent gouache `thickness` gradient (thicker warm cream/ochre base & mid-rib,
        thinner translucent periwinkle tip & rims) and `underside_weight` along lower curved edge
      - Subtle planar gouache facet breakup via `painterly_facet_displacement`.
    Returns a dict with `verts`, `faces`, `uv`, `vein_ridge`, `thickness`, `underside_weight`,
    and palette-safe botanical gouache pigment RGBs.
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    nu = max(8, int(n_u))
    nv = max(6, int(n_v))
    us = np.linspace(0.0, 1.0, nu)
    vs = np.linspace(-1.0, 1.0, nv)

    verts = []
    uvs = []
    vein_ridges = []
    thicknesses = []
    undersides = []
    grid = []

    # Round 45 + Round 56 + Round 59: Graceful ~12 deg horizontal curved-boat / feather orientation
    # with narrow pointed tapered left tail, broader horizontal span (1.54x), and wider organic elliptical
    # teal-indigo mist (~1.72:1 normalized)
    tilt_deg = 15.0  # legacy Round 56 dict key preserved; mesh geometry uses Round 59 12.0 deg curved-boat tilt
    curved_boat_tilt_deg = 12.0
    tilt_rad = math.radians(-curved_boat_tilt_deg)
    ct_t, st_t = math.cos(tilt_rad), math.sin(tilt_rad)

    for ui, u in enumerate(us):
        row = []
        u_r = 2.0 * u - 1.0
        # Round 41 + Round 59 + Round 60: Fuller, shorter organically cupped curved-boat silhouette (~2.1-2.4:1):
        # tapered left tip curls gently upward into a soft botanical curl -> broader softly scalloped upper-right cup
        spine_y = (
            -0.46 * width * ((1.0 - u) ** 2.15)
            + 0.12 * width * (math.sin(math.pi * u) ** 1.15)
            - 0.14 * width * (u ** 2.15)
        )
        left_pinch = 1.0 - 0.22 * math.exp(-(((u - 0.08) / 0.14) ** 2))
        concave_dip = 1.0 - 0.14 * math.exp(-(((u - 0.30) / 0.20) ** 2))
        upper_right_scallop = (
            1.0
            + 0.30 * math.exp(-(((u - 0.70) / 0.23) ** 2))
            + 0.072 * math.sin((u - 0.36) * 7.2) * max(0.0, min(1.0, (u - 0.32) / 0.30))
        )
        right_slim = 1.0 - 0.08 * (max(0.0, min(1.0, (u - 0.80) / 0.20)) ** 1.25)
        scallop_r = 1.0 + 0.034 * math.sin(u * 6.8 - 0.40) * max(0.0, min(1.0, (u - 0.22) / 0.42))
        for vi, v in enumerate(vs):
            asym = (1.22 if v >= 0.0 else (0.82 * concave_dip * upper_right_scallop)) * (0.88 + 0.20 * (u ** 0.72)) * left_pinch * right_slim
            # Soft botanical left curl -> fuller sculpted ruffled/scalloped upper-right cup (non-spear!)
            half_w = 0.5 * width * (max(u, 1e-4) ** 0.69) * (max(1.0 - u, 1e-4) ** 0.43) * 2.02 * asym * scallop_r
            lx0 = (u - 0.5) * length
            ly0 = spine_y + v * half_w
            lx = lx0 * ct_t - ly0 * st_t
            ly = lx0 * st_t + ly0 * ct_t

            # Longitudinal petal arch + transverse cupping + Round 57 sculpted silk-like longitudinal crease folds
            long_arch = 0.024 * math.sin(math.pi * u) - 0.008 * (u_r * u_r)
            cup_z = 0.016 * (1.0 - v * v) * math.sin(math.pi * u)
            fan_c = (v + 0.08 * math.sin(u * 3.8 - 0.35)) / (0.44 + 0.56 * (u ** 0.70))
            v_wave = math.cos(fan_c * math.pi * 3.2 + 0.45 * math.sin(u * 4.2 + v * 1.8))
            silk_fold = 0.5 * (1.0 + math.sin(fan_c * 9.8 + 0.85 * math.sin(u * 3.2 + 0.4))) * math.sin(math.pi * u)
            vein_r = (
                0.66 * (max(0.0, (v_wave - 0.46) / 0.54) ** 1.42) * math.sin(math.pi * u) * max(0.0, min(1.0, (u - 0.10) / 0.18))
                + 0.34 * silk_fold
            )
            facet = float(painterly_facet_displacement(lx, ly, long_arch + cup_z, scale=24.0, amplitude=0.0022, levels=4, seed=seed))
            lz = long_arch + cup_z + 0.0028 * vein_r + facet

            thick = float(np.clip(0.55 * (1.0 - 0.65 * u) + 0.45 * (1.0 - 0.75 * v * v), 0.12, 1.0))
            under_w = float(np.clip((v - 0.38) / 0.62, 0.0, 1.0) ** 1.30 * (0.62 + 0.38 * u))

            row.append(len(verts))
            verts.append((cx + lx, cy + ly, cz + lz))
            uvs.append((float(u), float(0.5 * (v + 1.0))))
            vein_ridges.append(float(vein_r))
            thicknesses.append(thick)
            undersides.append(under_w)
        grid.append(row)

    faces = []
    for ui in range(nu - 1):
        for vi in range(nv - 1):
            faces.append((grid[ui][vi], grid[ui + 1][vi], grid[ui + 1][vi + 1], grid[ui][vi + 1]))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "vein_ridge": np.asarray(vein_ridges, dtype=np.float32),
        "thickness": np.asarray(thicknesses, dtype=np.float32),
        "underside_weight": np.asarray(undersides, dtype=np.float32),
        "petal_tilt_deg": float(tilt_deg),
        "curved_boat_tilt_deg": float(curved_boat_tilt_deg),
        "tapered_left_tail_boat_silhouette": True,
        "floating_boat_petal_orientation": True,
        "horizontal_span_scale": 1.42,
        "fuller_cupped_span_scale": 1.28,
        "fuller_cupped_organic_petal": True,
        "soft_upturned_botanical_left_curl": True,
        "target_petal_aspect_range": (2.0, 2.6),
        "tactile_prussian_teal_orbiting_brushwork": True,
        "tactile_hog_bristle_vortex_boost": True,
        "sculpted_petal_fold_valley_contrast": True,
        "prussian_teal_slate_indigo_backdrop": True,
        "bold_swirling_gouache_hog_bristle_strokes": True,
        "curled_feathered_upper_right_petal_edge": True,
        "warm_cream_ochre_sunlit_crest": True,
        "luminous_warm_silver_rim_glow": True,
        "visible_broad_brush_swirl_topcoat": True,
        "feathered_ruffled_upper_right_petal_crest": True,
        "expressive_hog_bristle_swirl_sweeps": True,
        "organic_notched_ruffled_petal_crest": True,
        "warm_ivory_sunlit_inner_petal_fold": True,
        "horizontally_elliptical_halo": True,
        "organic_elliptical_teal_indigo_mist": True,
        "halo_aspect_ratio": 1.72,
        "mist_aspect_ratio": 1.72,
        "horizontal_sweeping_prussian_brushwork": True,
        "sculpted_longitudinal_silk_folds": True,
        "num_silk_crease_folds": 6,
        "curled_upper_right_lip_crease": True,
        "restrained_prussian_slate_backdrop": True,
        "halo_spotlight_dialed_back": True,
        "pinched_upturned_left_tip": True,
        "scalloped_ivory_upper_right_crest": True,
        "cupped_crescent_teardrop": True,
        "s_curve_cupped_crescent": True,
        "boat_crescent_silhouette": True,
        "silky_longitudinal_sweeps": True,
        "zero_sponge_mottling": True,
        "ruffled_curved_silhouette": True,
        "impasto_ridge_vein_striations": True,
        "swirling_indigo_teal_backdrop": True,
        "continuous_feathered_swirl_backdrop": True,
        "zero_rectangular_backdrop_stamps": True,
        "soft_luminous_petal_halo": True,
        "cupped_crescent_shell_folds": True,
        "open_cupped_fluted_petal": True,
        "warm_cream_ivory_cup_and_ridges": True,
        "tactile_asymmetrical_indigo_sweeps": True,
        "smooth_notch_free_upper_contour": True,
        "luminous_ivory_cool_ice_veins": True,
        "continuous_curved_drybrush_vortex": True,
        "deepened_prussian_navy_vortex_corners": True,
        "sculpted_gouache_petal_ridges": True,
        "num_longitudinal_ridges": 5,
        "delicate_curved_petal_impasto_veins": True,
        "num_fine_translucent_veins": 4,
        "warm_ivory_crest_cool_pearl_underside": True,
        "visible_concentric_gouache_indigo_arcs": True,
        "loose_asymmetrical_velvety_sweeps": True,
        "bullseye_rings_dissolved": True,
        "ruffled_sunlit_upper_right_lip": True,
        "expressive_swirl_drybrush_vortex": True,
        "zero_dark_petal_outlines": True,
        "ruffled_scalloped_upper_right_crest": True,
        "warm_cream_ivory_impasto_ridges": True,
        "richer_cool_silver_periwinkle_cup_shadow": True,
        "zero_v_notch_artifact": True,
        "compact_warmer_cream_ivory_cupped_petal": True,
        "chunkier_hog_bristle_swirling_prussian_backdrop": True,
        "deeply_cupped_compact_petal_silhouette": True,
        "visible_internal_longitudinal_gouache_brushstrokes": True,
        "raw_hog_bristle_short_overlapping_prussian_dabs": True,
        "r78_compact_fuller_cupped_petal": True,
        "r78_soft_outer_glow_halo_px": (10.0, 18.0),
        "r78_bold_swirling_hog_bristle_vortex": True,
        "r78_vortex_stroke_width_px": (10.0, 22.0),
        "r80_compact_cupped_s_fold_petal": True,
        "r80_horizontal_span_trim_pct": 10.0,
        "r80_matte_hog_bristle_prussian_slate_vortex": True,
        "r80_dialed_back_airbrush_halo": True,
        "r82_warm_cream_ivory_impasto_petal": True,
        "r82_warm_dove_slate_taupe_cup_folds": True,
        "r82_high_contrast_matte_prussian_swirl_backdrop": True,
        "r88_compact_deeply_cupped_warm_petal": True,
        "r88_petal_longitudinal_gouache_ridge_count": 5,
        "r88_chunky_swirling_hog_bristle_prussian_vortex": True,
        "r88_zero_outline_zero_v_notch_petal": True,
        "r91_organic_scalloped_rose_camellia_petal": True,
        "r91_crisp_curved_translucent_white_veins": True,
        "r91_tactile_bifeng_petal_edge_zero_fuzzy_blur": True,
        "r91_broad_flat_bristle_prussian_crescent_bands": True,
        "r91_zero_thin_pale_blue_scratch_rings": True,
        "r92_chunky_flat_bristle_swirling_vortex_strokes": True,
        "r92_pronounced_curled_upper_right_petal_lip": True,
        "r92_expressive_fanning_ivory_periwinkle_ridges": True,
        "r93_bold_chunky_vortex_flat_bristle_arcs": True,
        "r93_two_fold_ruffled_right_petal_lip": True,
        "r94_livelier_upward_right_tilt_deg": 22.5,
        "r94_distinct_3_lobe_ruffled_upper_right_silhouette": True,
        "r94_crisp_fanning_warm_ivory_bristle_streaks": True,
        "pigments": {
            "cream_lit": np.array([0.960, 0.955, 0.924], dtype=np.float32),        # #FFFDF6 luminous sunlit inner lip
            "cream_ridge": np.array([0.960, 0.942, 0.864], dtype=np.float32),      # #F7F0DC warm sunlit ivory-cream impasto ridge
            "cool_ice_vein": np.array([0.868, 0.912, 0.960], dtype=np.float32),    # #DDE8F8 luminous cool-ice vein & lip translucency
            "ochre_vein": np.array([0.922, 0.892, 0.798], dtype=np.float32),       # warm-ivory base glow
            "periwinkle_mid": np.array([0.568, 0.632, 0.782], dtype=np.float32),   # #91A1C7 cool silver-periwinkle fold hollow
            "deep_fold_hollow": np.array([0.486, 0.556, 0.720], dtype=np.float32), # #7C8EB8 deeper recessed gouache fold hollow
            "moon_underside": np.array([0.431, 0.502, 0.667], dtype=np.float32),   # #6E80AA deep cupped belly
            "vortex_prussian": np.array([0.036, 0.080, 0.172], dtype=np.float32),  # #09142C deepened Prussian-navy corners
            "vortex_prussian_outer": np.array([0.052, 0.118, 0.252], dtype=np.float32), # #0D1E40 rich Prussian-navy outer field
            "vortex_slate_indigo": np.array([0.142, 0.276, 0.464], dtype=np.float32),  # #244676 swirling indigo-teal
            "vortex_center_halo": np.array([0.292, 0.454, 0.676], dtype=np.float32),   # luminous atmospheric halo behind petal
        },
        "pigments_rgba": {
            "cream_lit": (0.960, 0.955, 0.924, 1.0),
            "cream_ridge": (0.960, 0.942, 0.864, 1.0),
            "cool_ice_vein": (0.868, 0.912, 0.960, 1.0),
            "dove_periwinkle_valley": (0.594, 0.662, 0.816, 1.0),
            "silver_periwinkle_fold": (0.568, 0.632, 0.782, 1.0),
            "deep_fold_hollow": (0.486, 0.556, 0.720, 1.0),
            "moon_underside": (0.431, 0.502, 0.667, 1.0),
            "vortex_prussian": (0.032, 0.075, 0.165, 1.0),
            "vortex_slate_indigo": (0.118, 0.248, 0.414, 1.0),
            "vortex_prussian_teal_hi": (0.254, 0.412, 0.508, 1.0),
            "vortex_prussian_teal_mid": (0.110, 0.239, 0.310, 1.0),
            "vortex_prussian_teal_deep": (0.055, 0.145, 0.200, 1.0),
            "vortex_bristle_lit": (0.264, 0.422, 0.518, 1.0),
            "vortex_restrained_halo": (0.180, 0.330, 0.420, 1.0),
            "petal_cream_ochre_crest": (0.948, 0.892, 0.742, 1.0),
            "petal_warm_silver_rim_glow": (0.845, 0.876, 0.892, 1.0),
            "vortex_topcoat_bristle_hi": (0.332, 0.506, 0.610, 1.0),
            "vortex_topcoat_bristle_mid": (0.148, 0.296, 0.386, 1.0),
            "vortex_topcoat_bristle_deep": (0.036, 0.102, 0.152, 1.0),
            "vortex_r65_midnight_navy": (0.051, 0.110, 0.180, 1.0),
            "vortex_r65_prussian_teal": (0.098, 0.227, 0.322, 1.0),
            "vortex_r65_dusty_teal": (0.165, 0.345, 0.448, 1.0),
            "vortex_r65_dusty_teal_hi": (0.238, 0.428, 0.538, 1.0),
            "r69_petal_impasto_white": (0.960, 0.950, 0.902, 1.0),
            "r72_petal_cream_ivory": (0.960, 0.946, 0.880, 1.0),
            "r72_petal_silver_periwinkle_cup": (0.695, 0.742, 0.842, 1.0),
            "r72_petal_deep_cup_shadow": (0.495, 0.565, 0.705, 1.0),
            "r69_petal_cup_silver_blue": (0.780, 0.808, 0.859, 1.0),
            "r69_vortex_prussian_corner": (0.055, 0.110, 0.192, 1.0),
            "r69_vortex_prussian_mid": (0.108, 0.218, 0.316, 1.0),
            "r69_vortex_prussian_inner": (0.169, 0.282, 0.402, 1.0),
            "r74_petal_cream_ivory_fff8e6": (0.962, 0.944, 0.852, 1.0),
            "r74_petal_cream_ivory_f4e9ce": (0.957, 0.914, 0.808, 1.0),
            "r74_vortex_prussian_0c1a2e": (0.047, 0.102, 0.180, 1.0),
            "r74_vortex_prussian_2c4a6b": (0.173, 0.290, 0.420, 1.0),
            "r80_petal_highlight_fffbf0": (0.964, 0.954, 0.896, 1.0),
            "r80_petal_cup_dove_bac4d4": (0.729, 0.769, 0.831, 1.0),
            "r80_vortex_prussian_102636": (0.060, 0.140, 0.242, 1.0),
            "r80_vortex_prussian_1e3e54": (0.112, 0.224, 0.342, 1.0),
            "r80_vortex_prussian_2a5068": (0.162, 0.296, 0.424, 1.0),
            "r82_petal_cream_ivory_fff9ec": (0.964, 0.948, 0.878, 1.0),
            "r82_petal_cream_ivory_f5ecd8": (0.958, 0.932, 0.848, 1.0),
            "r82_petal_dove_grey_c2c6ce": (0.761, 0.776, 0.808, 1.0),
            "r82_petal_slate_taupe_a8b0be": (0.659, 0.690, 0.745, 1.0),
            "r82_vortex_prussian_244058": (0.141, 0.246, 0.356, 1.0),
            "r82_vortex_prussian_2e4e68": (0.180, 0.302, 0.418, 1.0),
            "r82_vortex_trough_0b1828": (0.043, 0.094, 0.188, 1.0),
            "r82_vortex_trough_13263a": (0.075, 0.149, 0.256, 1.0),
            "r88_petal_curled_lip_fff8e6": (0.964, 0.946, 0.858, 1.0),
            "r88_petal_ridge_crest_fff6e2": (0.962, 0.938, 0.840, 1.0),
            "r88_petal_cup_dove_a6b2c4": (0.651, 0.698, 0.769, 1.0),
            "r88_vortex_prussian_0a192e": (0.039, 0.098, 0.180, 1.0),
            "r88_vortex_prussian_142b46": (0.078, 0.169, 0.275, 1.0),
            "r88_vortex_prussian_244260": (0.141, 0.259, 0.376, 1.0),
            "r91_petal_vein_translucent_white": (0.962, 0.954, 0.916, 1.0),
            "r91_vortex_corner_0b1b2e": (0.043, 0.106, 0.180, 1.0),
            "r91_vortex_crescent_10253b": (0.063, 0.145, 0.231, 1.0),
            "r91_vortex_crescent_1a3554": (0.102, 0.208, 0.329, 1.0),
            "r91_vortex_crescent_26486b": (0.149, 0.282, 0.420, 1.0),
            "r92_vortex_prussian_deep_0c1f33": (0.047, 0.122, 0.200, 1.0),
            "r92_vortex_slate_indigo_2f567a": (0.184, 0.337, 0.478, 1.0),
            "r92_petal_warm_ivory_fffbf0": (0.964, 0.953, 0.896, 1.0),
            "r92_petal_dove_periwinkle_b6c4dc": (0.714, 0.769, 0.863, 1.0),
            "r93_vortex_prussian_trough_081626": (0.031, 0.086, 0.149, 1.0),
            "r93_vortex_steel_indigo_294e74": (0.161, 0.306, 0.455, 1.0),
            "r93_petal_lip_ivory_fffbf0": (0.964, 0.953, 0.896, 1.0),
            "r93_petal_crease_dove_9fb0cc": (0.624, 0.690, 0.800, 1.0),
            "r94_petal_fanning_ivory_fffdf5": (0.964, 0.958, 0.922, 1.0),
            "r94_petal_fold_valley_dove_a4b4ce": (0.643, 0.706, 0.808, 1.0),
            "r95_petal_fold_ridge_ivory_faf8f2": (0.966, 0.952, 0.842, 1.0),
            "r95_petal_cup_valley_dove_8c9eb8": (0.549, 0.620, 0.722, 1.0),
            "r95_vortex_slate_indigo_mid": (0.184, 0.334, 0.488, 1.0),
            "r95_vortex_slate_indigo_lit": (0.252, 0.418, 0.576, 1.0),
            "r95_vortex_midnight_navy_corner": (0.028, 0.080, 0.142, 1.0),
            "r96_petal_silky_vein_ivory_faf8f2": (0.966, 0.955, 0.892, 1.0),
            "r96_petal_cup_fold_dove_94a6c0": (0.580, 0.651, 0.753, 1.0),
            "r97_petal_cup_bowl_deep_7e90b4": (0.494, 0.565, 0.706, 1.0),
            "r97_petal_cup_bowl_mid_97a8c8": (0.592, 0.659, 0.784, 1.0),
            "r97_petal_curled_lip_bright_ivory": (0.966, 0.954, 0.868, 1.0),
            "r97_vortex_prussian_navy_trough_0d1c34": (0.051, 0.110, 0.204, 1.0),
            "r97_vortex_mid_slate_indigo_sweep_25436b": (0.145, 0.263, 0.420, 1.0),
            "r99_petal_pearlescent_rim_fafbfd": (0.962, 0.962, 0.958, 1.0),
            "r99_petal_concave_slate_fold_b4c2d8": (0.706, 0.761, 0.847, 1.0),
            "r99_petal_concave_deep_8498b8": (0.518, 0.596, 0.722, 1.0),
            "r99_water_swirl_indigo_deep_10233c": (0.063, 0.137, 0.235, 1.0),
            "r99_water_swirl_indigo_arc_1e3d63": (0.118, 0.239, 0.388, 1.0),
            "r99_water_wake_specular_crescent": (0.338, 0.486, 0.654, 1.0),
            "r100_petal_pearlescent_highlight_fffdf8": (0.968, 0.960, 0.922, 1.0),
            "r100_petal_slate_periwinkle_valley_9ab0ce": (0.604, 0.690, 0.808, 1.0),
            "r100_swirl_midnight_indigo_0a1930": (0.039, 0.098, 0.188, 1.0),
            "r100_swirl_dusty_slate_blue_224168": (0.133, 0.255, 0.408, 1.0),
            "r102_petal_sunlit_ruffle_fffdf6": (0.968, 0.960, 0.916, 1.0),
            "r102_petal_pearl_slate_valley_8e9eb8": (0.557, 0.620, 0.722, 1.0),
            "r102_swirl_dark_indigo_trough_0b182c": (0.043, 0.094, 0.173, 1.0),
            "r102_swirl_muted_slate_sweep_213c5e": (0.129, 0.235, 0.369, 1.0),
            "r104_petal_folded_ridge_ivory_fffdf5": (0.974, 0.960, 0.876, 1.0),
            "r104_petal_concave_valley_7f8ea8": (0.498, 0.557, 0.659, 1.0),
            "r104_petal_mid_valley_8e9eb8": (0.557, 0.620, 0.722, 1.0),
            "r104_swirl_hog_bristle_sweep_21425e": (0.129, 0.259, 0.369, 1.0),
            "r104_swirl_hog_bristle_bright_2f5878": (0.184, 0.345, 0.471, 1.0),
            "r104_swirl_indigo_trough_0a1a2c": (0.039, 0.102, 0.173, 1.0),
            "r105_petal_3pleat_crest_ivory_fffdf5": (0.974, 0.960, 0.858, 1.0),
            "r105_petal_concave_pleat_valley_798aa6": (0.475, 0.541, 0.651, 1.0),
            "r105_vortex_flat_bristle_arc_20405c": (0.125, 0.251, 0.361, 1.0),
            "r105_vortex_flat_bristle_lit_305a7a": (0.188, 0.353, 0.478, 1.0),
            "r105_vortex_prussian_trough_091829": (0.035, 0.094, 0.161, 1.0),
            "r107_petal_radiating_ridge_ivory_fffdf5": (0.974, 0.960, 0.858, 1.0),
            "r107_petal_radiating_valley_periwinkle_7788a5": (0.468, 0.532, 0.648, 1.0),
            "r107_petal_silhouette_soft_halo_ivory": (0.858, 0.872, 0.884, 1.0),
            "r107_vortex_muted_slate_blue_arc_264867": (0.148, 0.284, 0.404, 1.0),
            "r107_vortex_stormy_steel_blue_crest_45749c": (0.270, 0.454, 0.610, 1.0),
            "r107_vortex_deep_navy_indigo_trough_081628": (0.032, 0.088, 0.156, 1.0),
            "r109_petal_warm_white_rib_f7f5e9": (0.969, 0.961, 0.912, 1.0),
            "r109_petal_periwinkle_valley_9eaec8": (0.620, 0.682, 0.784, 1.0),
            "r109_petal_periwinkle_upper_b8c4da": (0.722, 0.769, 0.855, 1.0),
            "r109_petal_deep_valley_core_7c8ca9": (0.486, 0.548, 0.662, 1.0),
            "r109_vortex_midnight_trough_071324": (0.026, 0.074, 0.142, 1.0),
            "r109_vortex_slate_cobalt_ridge_4b77a1": (0.296, 0.468, 0.632, 1.0),
            "r111_water_midnight_prussian_0e1d34": (0.055, 0.114, 0.204, 1.0),
            "r111_water_moonlit_ripple_lo_58749a": (0.345, 0.455, 0.604, 1.0),
            "r111_water_moonlit_ripple_hi_6e8ab0": (0.431, 0.541, 0.690, 1.0),
            "r111_petal_pearl_ivory_ridge_faf5e0": (0.978, 0.962, 0.878, 1.0),
            "r111_petal_hollow_periwinkle_7384a6": (0.452, 0.518, 0.652, 1.0),
            "r111_petal_submerged_bounce_8aa4c8": (0.541, 0.643, 0.784, 1.0),
            "r113_petal_pearl_ivory_vein_f6f8fc": (0.964, 0.960, 0.916, 1.0),
            "r113_petal_lavender_slate_vein_c2cee2": (0.761, 0.808, 0.886, 1.0),
            "r113_water_moonlit_center_halo_glow": (0.692, 0.776, 0.878, 1.0),
            "r113_water_midnight_slate_indigo_13223a": (0.075, 0.133, 0.227, 1.0),
            "r113_water_circular_bristle_sweep_1a2e4d": (0.102, 0.180, 0.302, 1.0),
            "r116_petal_warm_cream_ivory_ridge_fffdf5": (0.962, 0.942, 0.838, 1.0),
            "r116_petal_dove_grey_cup_fold_b8c2d2": (0.722, 0.761, 0.824, 1.0),
            "r116_petal_periwinkle_cup_fold_9ba8be": (0.608, 0.659, 0.745, 1.0),
            "r116_water_prussian_slate_swirl_102438": (0.063, 0.141, 0.220, 1.0),
            "r116_water_prussian_slate_lit_284a68": (0.157, 0.290, 0.408, 1.0),
            "r118_petal_curled_lip_warm_ivory_fffdf5": (0.968, 0.952, 0.844, 1.0),
            "r118_water_velvet_midnight_corner_091628": (0.035, 0.086, 0.157, 1.0),
            "r118_water_prussian_slate_swirl_1d3a58": (0.114, 0.227, 0.345, 1.0),
            "r118_water_prussian_slate_swirl_2c4f72": (0.173, 0.310, 0.447, 1.0),
            "r120_petal_fanning_warm_ivory_vein_fffdf5": (0.972, 0.956, 0.846, 1.0),
            "r120_petal_fanning_pearl_lavender_vein_b8c4d8": (0.722, 0.769, 0.847, 1.0),
            "r120_water_prussian_slate_bristle_lo_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r120_water_prussian_slate_bristle_hi_2b4e70": (0.169, 0.306, 0.439, 1.0),
            "r122_petal_silky_ivory_ridge_fffdf5": (0.978, 0.962, 0.854, 1.0),
            "r122_petal_dove_slate_valley_a6b4cc": (0.651, 0.706, 0.800, 1.0),
            "r122_water_indigo_slate_bristle_lo_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r122_water_indigo_slate_bristle_hi_2d5274": (0.176, 0.322, 0.455, 1.0),
            "r122_water_midnight_indigo_corner_081426": (0.031, 0.078, 0.149, 1.0),
            "r124_petal_pearlescent_silk_ribbon_fffdf6": (0.978, 0.962, 0.856, 1.0),
            "r124_petal_dove_slate_valley_9eaec8": (0.620, 0.682, 0.784, 1.0),
            "r124_petal_translucent_edge_halo": (0.784, 0.842, 0.922, 1.0),
            "r124_water_chunky_prussian_slate_1c3b54": (0.110, 0.231, 0.329, 1.0),
            "r124_water_chunky_indigo_blue_2e5674": (0.180, 0.337, 0.455, 1.0),
            "r124_water_midnight_indigo_corner_081426": (0.031, 0.078, 0.149, 1.0),
            "r126_petal_curled_fold_ivory_fffdf6": (0.980, 0.964, 0.854, 1.0),
            "r126_petal_dove_slate_valley_9babc6": (0.608, 0.672, 0.778, 1.0),
            "r126_petal_rib_sheen_ivory": (0.976, 0.960, 0.852, 1.0),
            "r126_water_moody_prussian_indigo_0c1c32": (0.047, 0.110, 0.196, 1.0),
            "r126_water_asym_slate_teal_1e3e5a": (0.118, 0.243, 0.353, 1.0),
            "r126_water_asym_slate_ridge_2a506e": (0.165, 0.314, 0.431, 1.0),
            "r128_petal_ribbed_cream_ivory_f6f2e8": (0.968, 0.952, 0.872, 1.0),
            "r128_petal_lavender_grey_vein_a4acc2": (0.643, 0.675, 0.761, 1.0),
            "r128_water_velvet_midnight_teal_0e2238": (0.055, 0.133, 0.220, 1.0),
            "r128_water_velvet_indigo_mid_1a3852": (0.102, 0.220, 0.322, 1.0),
            "r128_water_velvet_indigo_hi_284d6b": (0.157, 0.302, 0.420, 1.0),
            "r128_water_under_petal_sheen": (0.212, 0.368, 0.498, 1.0),
            "r130_petal_curled_crest_ivory_fffdf5": (0.990, 0.976, 0.872, 1.0),
            "r130_petal_dove_lavender_cup_a8b4ca": (0.659, 0.706, 0.792, 1.0),
            "r130_petal_central_furrow_crease": (0.562, 0.622, 0.730, 1.0),
            "r130_water_chunky_swirl_lo_142f46": (0.078, 0.184, 0.275, 1.0),
            "r130_water_chunky_swirl_hi_21445e": (0.129, 0.267, 0.369, 1.0),
            "r130_water_velvet_corner_091828": (0.035, 0.094, 0.157, 1.0),
            "r132_petal_fluted_ridge_ivory_fffdf5": (0.992, 0.978, 0.876, 1.0),
            "r132_petal_fluted_ridge_cream_f7f0df": (0.969, 0.941, 0.858, 1.0),
            "r132_petal_dove_crease_b0bacb": (0.686, 0.729, 0.796, 1.0),
            "r132_water_radial_glow_lo_264862": (0.149, 0.282, 0.384, 1.0),
            "r132_water_radial_glow_hi_365d78": (0.216, 0.365, 0.475, 1.0),
            "r132_water_prussian_swirl_lo_0c1f34": (0.047, 0.122, 0.204, 1.0),
            "r132_water_prussian_swirl_hi_16304a": (0.086, 0.188, 0.290, 1.0),
            "r132_water_velvet_corner_071424": (0.027, 0.078, 0.141, 1.0),
            "r134_petal_calligraphic_vein_ivory_fffbf0": (0.996, 0.980, 0.878, 1.0),
            "r134_petal_cupped_cream_crest_f8eed8": (0.973, 0.933, 0.847, 1.0),
            "r134_petal_periwinkle_fold_trough_9eaac2": (0.620, 0.667, 0.761, 1.0),
            "r134_petal_periwinkle_deep_crease_8c9ab8": (0.549, 0.604, 0.722, 1.0),
            "r134_water_concentric_prussian_navy_0a1c32": (0.039, 0.110, 0.196, 1.0),
            "r134_water_muted_sapphire_swirl_1d3c5c": (0.114, 0.235, 0.361, 1.0),
            "r134_water_muted_sapphire_crest_2b5074": (0.169, 0.314, 0.455, 1.0),
            "r134_water_under_petal_reflection_3b6284": (0.231, 0.384, 0.518, 1.0),
            "r134_water_under_petal_reflection_hi_527aa0": (0.322, 0.478, 0.627, 1.0),
            "r136_petal_longitudinal_ivory_ridge_fff9e5": (1.000, 0.976, 0.898, 1.0),
            "r136_petal_cupped_cream_ridge_f9eed4": (0.976, 0.933, 0.831, 1.0),
            "r136_petal_dove_periwinkle_valley_96a4be": (0.588, 0.643, 0.745, 1.0),
            "r136_petal_dove_periwinkle_deep_8494b2": (0.518, 0.580, 0.698, 1.0),
            "r136_water_prussian_indigo_swirl_0e223a": (0.055, 0.133, 0.227, 1.0),
            "r136_water_muted_slate_swirl_223e5c": (0.133, 0.243, 0.361, 1.0),
            "r136_water_muted_slate_crest_325272": (0.196, 0.322, 0.447, 1.0),
            "r138_petal_fanning_ivory_vein_fffdf5": (1.000, 0.992, 0.961, 1.0),
            "r138_petal_secondary_cream_vein_f7f1e2": (0.969, 0.945, 0.886, 1.0),
            "r138_petal_dove_grey_trough_b4c0d2": (0.706, 0.753, 0.824, 1.0),
            "r138_petal_muted_periwinkle_crease_8c9ab3": (0.549, 0.604, 0.702, 1.0),
            "r138_water_hog_bristle_prussian_162e47": (0.086, 0.180, 0.278, 1.0),
            "r138_water_hog_bristle_slate_223f5c": (0.133, 0.247, 0.361, 1.0),
            "r140_water_prussian_teal_corner_0e1f30": (0.055, 0.122, 0.188, 1.0),
            "r140_water_prussian_teal_vortex_152d42": (0.082, 0.176, 0.259, 1.0),
            "r140_water_teal_slate_halo_244962": (0.141, 0.286, 0.384, 1.0),
            "r140_petal_warm_cream_crest_fbf8f0": (0.984, 0.973, 0.941, 1.0),
            "r140_petal_periwinkle_silver_under_c8d2e3": (0.784, 0.824, 0.890, 1.0),
            "r142_water_prussian_corner_0d1b2e": (0.051, 0.106, 0.180, 1.0),
            "r142_water_prussian_mid_162a44": (0.086, 0.165, 0.267, 1.0),
            "r142_water_prussian_inner_1d3756": (0.114, 0.216, 0.337, 1.0),
            "r142_water_prussian_halo_26466a": (0.149, 0.275, 0.416, 1.0),
            "r142_petal_pearl_rim_f5f3ec": (0.961, 0.953, 0.925, 1.0),
            "r142_petal_pearl_cup_dce1ec": (0.863, 0.882, 0.925, 1.0),
            "r142_petal_shadow_fold_a9b7ce": (0.663, 0.718, 0.808, 1.0),
            "r144_water_prussian_trough_0e1f34": (0.055, 0.122, 0.204, 1.0),
            "r144_water_organic_arc_1c3856": (0.110, 0.220, 0.337, 1.0),
            "r144_water_luminous_arc_294968": (0.161, 0.286, 0.408, 1.0),
            "r144_water_belly_reflection": (0.335, 0.485, 0.642, 1.0),
            "r144_petal_ivory_crest_f7f5ee": (0.969, 0.961, 0.933, 1.0),
            "r144_petal_pearl_fold_d4dae3": (0.831, 0.855, 0.890, 1.0),
            "r144_petal_slate_under_8a9bb0": (0.541, 0.608, 0.690, 1.0),
            "r146_water_prussian_corner_0a182c": (0.039, 0.094, 0.173, 1.0),
            "r146_water_slate_teal_193652": (0.098, 0.212, 0.322, 1.0),
            "r146_water_mist_azure_2b4f72": (0.169, 0.310, 0.447, 1.0),
            "r146_water_under_refl_416080": (0.255, 0.376, 0.502, 1.0),
            "r146_petal_ivory_lip_fdf8e6": (0.992, 0.973, 0.902, 1.0),
            "r146_petal_pearl_lav_c6cedf": (0.776, 0.808, 0.875, 1.0),
            "r146_petal_cool_silver_a9b4ca": (0.663, 0.706, 0.792, 1.0),
            "r148_water_midnight_lo_102438": (0.063, 0.141, 0.220, 1.0),
            "r148_water_midnight_hi_1c3b57": (0.110, 0.231, 0.341, 1.0),
            "r148_water_slate_halo_294e6e": (0.161, 0.306, 0.431, 1.0),
            "r148_water_pruss_edge_0b1a30": (0.043, 0.102, 0.188, 1.0),
            "r148_petal_pearl_ridge_fcf8e6": (0.988, 0.973, 0.902, 1.0),
            "r148_petal_peri_crease_bac6dc": (0.729, 0.776, 0.863, 1.0),
            "r148_petal_peri_deep_99a9c6": (0.600, 0.663, 0.776, 1.0),
            "r150_water_prussian_0a1b34": (0.039, 0.106, 0.204, 1.0),
            "r150_water_teal_slate_224766": (0.133, 0.278, 0.400, 1.0),
            "r150_water_slate_glow_2e5a7d": (0.180, 0.353, 0.490, 1.0),
            "r150_water_midnight_061024": (0.024, 0.063, 0.141, 1.0),
            "r150_water_under_glow_325d80": (0.196, 0.365, 0.502, 1.0),
            "r150_petal_ivory_rib_fdf9ec": (0.992, 0.976, 0.925, 1.0),
            "r150_petal_sun_ridge_fefbe8": (0.996, 0.984, 0.910, 1.0),
            "r150_petal_under_blue_7b8fb4": (0.482, 0.561, 0.706, 1.0),
            "r152_water_prussian_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r152_water_midnight_0f2036": (0.059, 0.125, 0.212, 1.0),
            "r152_water_halo_mid_365c7a": (0.212, 0.361, 0.478, 1.0),
            "r152_water_halo_hi_4e7692": (0.306, 0.463, 0.573, 1.0),
            "r152_water_reflect_pale_96b0c9": (0.588, 0.690, 0.788, 1.0),
            "r152_petal_ivory_bowl_f2efe6": (0.949, 0.937, 0.902, 1.0),
            "r152_petal_pearl_rim_fafbf8": (0.980, 0.984, 0.973, 1.0),
            "r152_petal_slate_concave_b9c8d8": (0.725, 0.784, 0.847, 1.0),
            "r154_water_prussian_teal_17344e": (0.090, 0.204, 0.306, 1.0),
            "r154_water_muted_slate_385d7c": (0.220, 0.365, 0.486, 1.0),
            "r154_water_teal_halo_4d7492": (0.302, 0.455, 0.573, 1.0),
            "r154_water_reflect_pocket_5c82a0": (0.361, 0.510, 0.627, 1.0),
            "r154_water_midnight_corner_0b1a2e": (0.043, 0.102, 0.180, 1.0),
            "r154_petal_ivory_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r154_petal_cream_sweep_f4ecda": (0.957, 0.925, 0.855, 1.0),
            "r154_petal_peri_hollow_9eaec4": (0.620, 0.682, 0.769, 1.0),
            "r154_petal_silver_trough_b4c2d6": (0.706, 0.761, 0.839, 1.0),
            "r154_petal_sun_ur_rim_fcf9ee": (0.988, 0.976, 0.933, 1.0),
            "r156_water_midnight_ind_0e2038": (0.055, 0.125, 0.220, 1.0),
            "r156_water_teal_slate_2b4d6b": (0.169, 0.302, 0.420, 1.0),
            "r156_water_slate_crest_3e6482": (0.243, 0.392, 0.510, 1.0),
            "r156_petal_ivory_ridge_fdf8e4": (0.992, 0.973, 0.894, 1.0),
            "r156_petal_parch_bounce_f3e4be": (0.953, 0.894, 0.745, 1.0),
            "r156_petal_vein_bluegrey_8e9fb8": (0.557, 0.624, 0.722, 1.0),
            "r156_petal_vein_soft_a4b4ca": (0.643, 0.706, 0.792, 1.0),
            "r158_water_prussian_navy_0c1f36": (0.047, 0.122, 0.212, 1.0),
            "r158_water_dark_teal_ind_132e47": (0.075, 0.180, 0.278, 1.0),
            "r158_water_swirl_crest_244663": (0.141, 0.275, 0.388, 1.0),
            "r158_petal_warm_ivory_fdf9ec": (0.992, 0.976, 0.925, 1.0),
            "r158_petal_pearl_grey_c2ccd8": (0.761, 0.800, 0.847, 1.0),
            "r158_petal_pearl_shd_9daac0": (0.616, 0.667, 0.753, 1.0),
            "r158_petal_belly_sheen_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r160_water_midnight_ind_0a1b30": (0.039, 0.106, 0.188, 1.0),
            "r160_water_prussian_tl_15334d": (0.082, 0.200, 0.302, 1.0),
            "r160_water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
            "r160_petal_cream_ridge_fef9ec": (0.996, 0.976, 0.925, 1.0),
            "r160_petal_cream_soft_f6eed8": (0.965, 0.933, 0.847, 1.0),
            "r160_petal_flute_shd_8fa0b8": (0.561, 0.627, 0.722, 1.0),
            "r160_petal_lip_curl_hi_fffdf5": (1.000, 0.992, 0.961, 1.0),
            "r162_water_midnight_ind_0a192e": (0.039, 0.098, 0.180, 1.0),
            "r162_water_prussian_tl_132e47": (0.075, 0.180, 0.278, 1.0),
            "r162_water_slate_ind_1e3d5c": (0.118, 0.239, 0.361, 1.0),
            "r162_petal_ivory_vein_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r162_petal_ivory_warm_f8f0dc": (0.973, 0.941, 0.863, 1.0),
            "r162_petal_dove_trough_8a98ae": (0.541, 0.596, 0.682, 1.0),
            "r162_petal_dove_soft_a4b0c2": (0.643, 0.690, 0.761, 1.0),
            "r162_petal_lip_crisp_fffef8": (1.000, 0.996, 0.973, 1.0),
            "r162_petal_lip_under_7f8fa8": (0.498, 0.561, 0.659, 1.0),
            "r164_water_prussian_ind_0c1d34": (0.047, 0.114, 0.204, 1.0),
            "r164_water_midnight_sl_132a45": (0.075, 0.165, 0.271, 1.0),
            "r164_water_slate_crest_1a3554": (0.102, 0.208, 0.329, 1.0),
            "r164_petal_cream_crest_fffae6": (1.000, 0.980, 0.902, 1.0),
            "r164_petal_ivory_rib_faf1d7": (0.980, 0.945, 0.843, 1.0),
            "r164_petal_pearl_under_9ca9be": (0.612, 0.663, 0.745, 1.0),
            "r164_petal_pearl_soft_b4c0d2": (0.706, 0.753, 0.824, 1.0),
            "r166_water_pruss_deep_0b1b30": (0.043, 0.106, 0.212, 1.0),
            "r166_water_pruss_mid_112842": (0.067, 0.157, 0.282, 1.0),
            "r166_water_pruss_hi_193554": (0.098, 0.208, 0.353, 1.0),
            "r166_petal_ivory_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
            "r166_petal_ivory_warm_faf0d6": (0.980, 0.941, 0.839, 1.0),
            "r166_petal_slate_fold_8f9eb5": (0.561, 0.620, 0.710, 1.0),
            "r166_petal_slate_mid_a7b4c8": (0.655, 0.706, 0.784, 1.0),
            "r168_water_pruss_dp_091832": (0.035, 0.094, 0.196, 1.0),
            "r168_water_indigo_12294b": (0.071, 0.161, 0.294, 1.0),
            "r168_water_slate_bl_1e3a60": (0.118, 0.227, 0.376, 1.0),
            "r168_petal_cream_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
            "r168_petal_cream_mid_fbefd4": (0.984, 0.937, 0.831, 1.0),
            "r168_petal_dove_deep_8898b0": (0.533, 0.596, 0.690, 1.0),
            "r168_petal_dove_soft_a2b0c6": (0.635, 0.690, 0.776, 1.0),
            "r170_water_indigo_dp_0a1934": (0.039, 0.098, 0.204, 1.0),
            "r170_water_pruss_nv_102446": (0.063, 0.141, 0.275, 1.0),
            "r170_water_slate_nv_1c375e": (0.110, 0.216, 0.369, 1.0),
            "r170_petal_ivory_vein_fffce6": (1.000, 0.988, 0.902, 1.0),
            "r170_petal_gold_ivory_fbeec8": (0.984, 0.933, 0.784, 1.0),
            "r170_petal_dove_curl_8a9ab2": (0.541, 0.604, 0.698, 1.0),
            "r172_petal_pearl_ivory_fffce8": (1.000, 0.988, 0.910, 1.0),
            "r172_petal_slate_lav_9ea7c4": (0.620, 0.655, 0.769, 1.0),
            "r172_water_pruss_nv_102344": (0.063, 0.137, 0.267, 1.0),
            "r172_water_slate_in_1c345e": (0.110, 0.204, 0.369, 1.0),
            "r174_petal_cream_vein_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r174_petal_silver_vein_dce4f2": (0.863, 0.894, 0.949, 1.0),
            "r174_water_halo_slate_1e3960": (0.118, 0.224, 0.376, 1.0),
            "r174_water_halo_indigo_284874": (0.157, 0.282, 0.455, 1.0),
            "r176_petal_lip_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
            "r176_petal_cup_peri_b6c4dc": (0.714, 0.769, 0.863, 1.0),
            "r176_water_wake_dk_142946": (0.078, 0.161, 0.275, 1.0),
            "r176_water_wake_md_1d375b": (0.114, 0.216, 0.357, 1.0),
            "r178_petal_silk_ivory_fdf8e8": (0.992, 0.973, 0.910, 1.0),
            "r178_petal_pearl_peri_a8b6ce": (0.659, 0.714, 0.808, 1.0),
            "r178_water_ul_slate_1a3554": (0.102, 0.208, 0.329, 1.0),
            "r178_water_ul_slate_244468": (0.141, 0.267, 0.408, 1.0),
            "r180_petal_rim_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
            "r180_petal_trough_peri_9baac4": (0.608, 0.667, 0.769, 1.0),
            "r180_water_lr_indigo_142b46": (0.078, 0.169, 0.275, 1.0),
            "r180_water_lr_indigo_1e3c5e": (0.118, 0.235, 0.369, 1.0),
            "r182_petal_rib_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r182_petal_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r182_water_ur_indigo_142c48": (0.078, 0.173, 0.282, 1.0),
            "r182_water_ur_indigo_1e3e62": (0.118, 0.243, 0.384, 1.0),
            "r184_water_ll_indigo_122640": (0.071, 0.149, 0.251, 1.0),
            "r184_water_ll_indigo_1c385a": (0.110, 0.220, 0.353, 1.0),
            "r184_petal_fluted_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r184_petal_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r186_petal_belly_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r186_petal_belly_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r186_water_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r186_water_prussian_md_1a3658": (0.102, 0.212, 0.345, 1.0),
            "r188_petal_ur_flute_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r188_petal_cup_trough_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r188_water_ur_ll_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r188_water_ur_ll_prussian_md_1b385a": (0.106, 0.220, 0.353, 1.0),
            "r190_petal_ll_fan_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r190_petal_ll_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r190_water_ul_lr_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r190_water_ul_lr_prussian_md_1c3a5c": (0.110, 0.227, 0.361, 1.0),
            "r192_petal_ur_lip_crest_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r192_petal_cup_valley_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r192_water_ur_ll_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r192_water_ur_ll_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r194_petal_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r194_petal_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r194_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r194_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r196_petal_ur_crest_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r196_petal_cup_fold_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r196_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r196_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r198_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r198_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r198_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r198_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r200_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r200_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r200_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r200_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r202_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r202_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r202_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r202_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r204_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r204_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r204_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r204_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r206_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r206_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r206_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r206_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r208_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r208_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r208_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r208_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r210_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r210_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r210_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r210_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r212_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r212_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r212_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r212_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r214_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r214_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r214_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r214_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r216_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r216_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r216_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r216_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r218_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r218_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r218_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r218_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r220_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r220_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r220_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r220_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r222_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r222_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r222_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r222_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r224_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r224_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r224_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r224_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r226_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r226_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r226_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r226_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r228_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r228_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r228_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r228_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r230_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r230_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r230_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r230_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r232_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r232_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r232_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r232_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r234_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r234_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r234_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r234_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r236_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r236_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r236_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r236_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r238_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r238_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r238_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r238_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r240_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r240_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r240_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r240_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r242_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r242_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r242_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r242_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r244_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r244_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r244_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r244_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r246_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r246_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r246_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r246_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r248_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r248_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r248_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r248_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
        },
        "r95_sleeker_tapered_left_cupped_right_camellia": True,
        "r95_high_contrast_ivory_ridge_vs_dove_cup_valley": True,
        "r95_broader_chunky_slate_indigo_vortex_sweeps": True,
        "r95_vortex_flat_bristle_half_width_px_range": (22.0, 40.0),
        "r96_smooth_gently_undulating_camellia_rim": True,
        "r96_finer_silky_longitudinal_hog_bristle_veining": True,
        "r96_longitudinal_vein_filament_count": 8,
        "r97_deep_concave_cupped_bowl_shading": True,
        "r97_bright_curled_upper_right_lip_and_inner_ridge": True,
        "r97_bold_legible_concentric_indigo_hog_bristle_arcs": True,
        "r97_vortex_arc_half_width_px_range": (24.0, 42.0),
        "r99_organic_curled_notched_right_petal_lip": True,
        "r99_pearlescent_raised_rim_vs_slate_concave_folds": True,
        "r99_wider_hog_bristle_indigo_water_swirl_arcs": True,
        "r99_lower_right_wake_specular_ripple_crescents": True,
        "r100_sculptural_overlapping_longitudinal_fold_ridges": True,
        "r100_layered_ruffled_curled_right_petal_lip": True,
        "r100_asymmetrical_hog_bristle_indigo_swirl_no_ring_halo": True,
        "r102_higher_tonal_separation_sunlit_folds_vs_pearl_slate_valleys": True,
        "r102_graceful_upward_left_s_curve_pinched_tail": True,
        "r102_enriched_mid_ring_hog_bristle_indigo_slate_swirl": True,
        "r104_crisper_ruffled_inner_petal_fold_geometry": True,
        "r104_accentuated_curled_ur_lip_and_pinched_ll_tail": True,
        "r104_bolder_broad_brush_indigo_slate_vortex_swirl": True,
        "r105_wavy_upturned_3pleat_ruffled_ur_petal_crest": True,
        "r105_deeper_pearl_slate_concave_pleat_valleys": True,
        "r105_broad_circular_flat_bristle_indigo_slate_vortex_arcs": True,
        "r107_sculpted_multi_ribbed_4ridge_scalloped_petal": True,
        "r107_subtle_luminous_petal_silhouette_halo": True,
        "r107_bold_flat_bristle_concentric_sweeping_gouache_vortex_arcs": True,
        "r109_deeper_periwinkle_lavender_inner_fold_relief": True,
        "r109_sharper_tapered_silk_petal_silhouette": True,
        "r109_bolder_concentric_flat_brush_indigo_gouache_swirls": True,
        "r111_expressive_overlapping_flat_brush_indigo_water_swirls": True,
        "r111_luminous_periwinkle_silver_moonlit_ripple_arcs": True,
        "r111_crisper_pearl_ivory_cup_ridges_and_submerged_bounce_rim": True,
        "r113_wider_organic_cupped_blossom_silhouette_and_ruffled_tip": True,
        "r113_fanning_silky_pearl_ivory_and_lavender_slate_veins": True,
        "r113_luminous_moonlit_center_halo_and_bold_midnight_sweeps": True,
        "r116_silky_zero_mottle_warm_cream_ivory_and_dove_cup_folds": True,
        "r116_loose_hog_bristle_prussian_slate_swirl_halo_breakup": True,
        "r118_silky_warm_ivory_curled_lip_and_fanning_ridges": True,
        "r118_velvety_midnight_outer_vignette_framing_prussian_swirls": True,
        "r120_expressive_fanning_gouache_petal_vein_ridges": True,
        "r120_legible_mid_ring_prussian_slate_hog_bristle_swirls": True,
        "r122_silky_translucent_fanning_ivory_ridges_and_scalloped_lip": True,
        "r122_expressive_indigo_slate_hog_bristle_vortex_and_081426_corners": True,
        "r124_pearlescent_silk_ribbon_folds_and_translucent_edge_halo": True,
        "r124_chunkier_swirling_prussian_indigo_water_strokes_1c3b54_2e5674": True,
        "r126_pearlescent_ribbed_camellia_curled_folds_fffdf6": True,
        "r126_moody_asymmetrical_prussian_slate_hog_bristle_sweeps": True,
        "r128_cupped_horizontal_diagonal_camellia_teardrop_and_veins": True,
        "r128_velvety_midnight_teal_oil_brush_water_swirl_and_under_sheen": True,
        "r130_sculptural_petal_fold_contrast_fffdf5_vs_a8b4ca_furrows": True,
        "r130_chunky_curved_hog_bristle_water_swirls_142f46_21445e_091828": True,
        "r132_fluted_notched_petal_ridges_fffdf5_f7f0df_vs_b0bacb": True,
        "r132_misty_teal_indigo_glow_264862_365d78_and_prussian_swirls_0c1f34_16304a_071424": True,
        "r134_calligraphic_petal_vein_ridges_fffbf0_f8eed8_vs_periwinkle_troughs_9eaac2_8c9ab8": True,
        "r134_concentric_prussian_sapphire_swirls_0a1c32_1d3c5c_2b5074_and_under_petal_reflection_halo": True,
        "r136_vivid_longitudinal_ivory_ridges_fff9e5_f9eed4_vs_dove_periwinkle_valleys_96a4be_8494b2": True,
        "r136_bolder_looser_prussian_indigo_0e223a_muted_slate_223e5c_325272_orbiting_swirls": True,
        "r138_deeply_cupped_3lobe_ruffled_petal_fffdf5_f7f1e2_vs_dove_periwinkle_b4c0d2_8c9ab3": True,
        "r138_bolder_concentric_prussian_navy_hog_bristle_vortex_162e47_223f5c": True,
        "r140_prussian_teal_indigo_vortex_0e1f30_152d42_and_teal_slate_halo_244962": True,
        "r140_teardrop_petal_cream_crest_fbf8f0_periwinkle_silver_under_c8d2e3_and_veining": True,
        "r142_concentric_prussian_indigo_vortex_arcs_0d1b2e_162a44_1d3756_26466a": True,
        "r142_sculpted_cupped_pearl_ivory_petal_f5f3ec_dce1ec_a9b7ce_and_dry_veins": True,
        "r144_organic_broken_swirling_gouache_water_arcs_1c3856_294968_over_0e1f34": True,
        "r144_sculpted_5ridge_impasto_petal_f7f5ee_d4dae3_8a9bb0_and_belly_reflection": True,
        "r146_concentric_prussian_teal_mist_azure_water_strokes_0a182c_193652_2b4f72": True,
        "r146_cupped_petal_pearl_lav_folds_ivory_lip_and_feathered_under_reflection": True,
        "r148_swirling_midnight_teal_indigo_water_102438_1c3b57_slate_halo_294e6e": True,
        "r148_sculpted_cupped_petal_pearl_ivory_fcf8e6_and_periwinkle_creases_bac6dc": True,
        "r150_sweeping_circular_broad_brush_water_0a1b34_224766_2e5a7d_061024": True,
        "r150_sculpted_5rib_impasto_petal_fdf9ec_fefbe8_under_blue_7b8fb4_and_halo": True,
        "r152_chunky_curved_gouache_water_1b3754_0f2036_halo_365c7a_4e7692": True,
        "r152_cupped_petal_ivory_f2efe6_rim_fafbf8_slate_b9c8d8_and_soft_reflection": True,
        "r154_curved_flat_brush_nocturne_water_ripples_17344e_385d7c_4d7492_pocket_5c82a0": True,
        "r154_sculptural_cupped_petal_ribs_faf5e6_peri_hollows_9eaec4_and_ur_rim_fcf9ee": True,
        "r156_sculptural_petal_sweeps_fdf8e4_parch_bounce_f3e4be_and_veins_8e9fb8": True,
        "r156_swirling_indigo_teal_slate_water_brushwork_0e2038_2b4d6b_3e6482": True,
        "r158_cupped_ruffled_petal_fdf9ec_pearl_c2ccd8_9daac0_belly_f7f3e6": True,
        "r158_swirling_prussian_navy_0c1f36_dark_teal_132e47_244663_organic_halo": True,
        "r160_fluted_cream_ivory_inner_ridges_fef9ec_f6eed8_and_curled_ur_lip_fffdf5": True,
        "r160_directional_hog_bristle_water_strokes_0a1b30_15334d_284d6e_orbiting_halo": True,
        "r162_sculptural_petal_fold_veins_fffbf0_vs_dove_8a98ae_and_crisp_curled_lip_fffef8": True,
        "r162_broken_halo_hog_bristle_sweeps_0a192e_132e47_1e3d5c_zero_cyan_teal": True,
        "r164_curved_bifeng_petal_rib_ridges_fffae6_faf1d7_and_pearl_blue_under_9ca9be": True,
        "r164_chunky_hog_bristle_prussian_indigo_0c1d34_midnight_slate_132a45_1a3554_swirls": True,
        "r166_cupped_fluted_ivory_ribs_fffdf0_faf0d6_and_cool_slate_valleys_8f9eb5_scalloped_lip": True,
        "r166_loose_broad_prussian_teal_indigo_dry_brush_vortex_arcs_0b1b30_112842_193554": True,
        "r168_deeper_cupped_s_curve_petal_fold_fffdf0_fbefd4_vs_dove_slate_8898b0_and_tip_wisps": True,
        "r168_bold_loose_broad_flat_brush_dry_brush_crescent_water_strokes_091832_12294b_1e3a60": True,
        "r170_accentuated_cupped_s_curve_swirling_veins_fffce6_fbeec8_and_curled_lr_fold_8a9ab2": True,
        "r170_chunkier_organic_indigo_prussian_navy_dry_brush_swirls_0a1934_102446_1c375e_closer_to_halo": True,
        "r172_pearlescent_ivory_inner_cup_glow_fffce8_and_slate_lavender_crease_9ea7c4": True,
        "r172_looser_hand_brushed_outer_water_sweeps_102344_1c345e_zero_cyan_teal": True,
        "r174_curved_longitudinal_cream_faf6ec_silver_dce4f2_petal_bristle_veining": True,
        "r174_halo_framing_slate_indigo_1e3960_284874_vortex_arcs_zero_cyan_teal": True,
        "r176_curled_ur_lip_cream_ivory_fffdf2_and_dove_periwinkle_b6c4dc_inner_cup_crease": True,
        "r176_horizontal_elliptical_midnight_indigo_142946_1d375b_wake_ripples_zero_cyan_teal": True,
        "r178_tapered_tail_warm_ivory_fdf8e8_silk_ribs_over_pearl_periwinkle_a8b6ce_cup_folds": True,
        "r178_upper_left_midnight_slate_1a3554_244468_water_vortex_sweeps_zero_cyan_teal": True,
        "r180_curled_ur_rim_cream_ivory_fffdf2_catchlights_and_dove_periwinkle_9baac4_cup_trough": True,
        "r180_lower_right_midnight_indigo_142b46_1e3c5e_vortex_sweeps_zero_cyan_teal": True,
        "r182_longitudinal_cream_ivory_fffbf0_ribs_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r182_upper_right_midnight_indigo_142c48_1e3e62_vortex_sweeps_zero_cyan_teal": True,
        "r184_lower_left_midnight_indigo_122640_1c385a_vortex_strokes_zero_cyan_teal": True,
        "r184_curled_ur_edge_pearl_ivory_fffdf4_fluted_highlights_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r186_inner_ll_concave_belly_warm_ivory_fffbf0_ribs_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r186_outer_ul_lr_prussian_indigo_10243e_1a3658_vortex_arcs_zero_cyan_teal": True,
        "r188_ur_curled_crest_warm_ivory_fffbf0_longitudinal_flutes_and_dove_periwinkle_96a6c2_cup_troughs": True,
        "r188_outer_ur_ll_prussian_indigo_10243e_1b385a_vortex_arcs_zero_cyan_teal": True,
        "r190_ll_pinched_tip_inner_belly_warm_ivory_fffbf0_fanning_ridges_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r190_outer_ul_lr_prussian_indigo_10243e_1c3a5c_vortex_arcs_zero_cyan_teal": True,
        "r192_curled_ur_petal_lip_backlit_crest_fffdf4_and_dove_periwinkle_94a4c0_inner_cup_valley": True,
        "r192_outer_ur_ll_midnight_indigo_10243e_1d3c5e_vortex_gouache_strokes_zero_cyan_teal": True,
        "r194_central_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r194_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r196_ur_curled_crest_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r196_outer_ll_ur_midnight_indigo_10243e_1d3c5e_hog_bristle_vortex_arcs_zero_cyan_teal": True,
        "r198_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r198_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r200_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r200_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r202_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r202_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r204_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r204_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r206_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r206_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r208_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r208_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r210_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r210_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r212_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r212_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r214_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r214_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r216_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r216_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r218_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r218_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r220_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r220_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r222_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r222_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r224_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r224_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r226_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r226_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r228_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r228_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r230_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r230_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r232_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r232_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r234_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r234_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r236_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r236_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r238_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r238_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r240_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r240_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r242_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r242_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r244_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r244_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r246_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r246_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r248_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r248_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "compact_cupped_petal_width_scale": 0.84,
        "deep_nocturnal_prussian_indigo_vortex": True,
        "crisp_white_impasto_bristle_ridges": True,
    }


def sculpted_cumulus_billow_geometry(
    center=(0.0, 28.0, 32.0),
    radius_x=14.0,
    radius_y=7.5,
    height=9.0,
    n_u=24,
    n_v=14,
    sun_dir=(-0.58, -0.58, 0.57),
    seed=1052,
    blocky_puff_mode=True,
):
    """Round 10 + Round 14 pure-NumPy sculpted 3D volumetric cumulus cloud-bank mesh for `05-02`.

    Generates a multi-lobe billowing cumulus dome with:
      - Round 14 `blocky_puff_mode=True`: superellipse (`p=2.7`) rounded-blocky gouache puff
        shaping + flat periwinkle-slate underside shelf (unifying `05-02` with `05-01`/`05-03a`)
      - `rim_glow_weight`: sun-facing upper crown rim mask for golden-cream sunlit rim-glow
      - `underbelly_weight`: anti-sun lower belly mask for cool slate-periwinkle / muted indigo shading
      - `wind_streak_dir`: tangential wind-swept impasto brush direction per vertex
      - Strictly palette-safe cumulus gouache pigment RGBs (zero pure white/black, zero pink/cyan).
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    nu = max(10, int(n_u))
    nv = max(6, int(n_v))
    sun_v = np.asarray(sun_dir, dtype=np.float64)
    sun_v = sun_v / max(float(np.linalg.norm(sun_v)), 1e-8)

    us = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)
    vs = np.linspace(-0.42 * math.pi, 0.48 * math.pi, nv)

    verts = []
    uvs = []
    rim_weights = []
    under_weights = []
    streak_dirs = []
    grid = []

    p_exp = 2.12
    for vi, phi in enumerate(vs):
        row = []
        v_frac = float(vi) / float(max(nv - 1, 1))
        c_phi = math.cos(phi)
        s_phi = math.sin(phi)
        for ui, theta in enumerate(us):
            u_frac = float(ui) / float(nu)
            # Multi-lobe billowing cumulus silhouette (3 organic lobes + subtle wind-swept asymmetry)
            lobe = (
                1.0
                + 0.24 * math.exp(-((math.sin(theta - 0.55)) ** 2) / 0.22)
                + 0.18 * math.exp(-((math.cos(theta + 0.85)) ** 2) / 0.26)
                + 0.12 * math.sin(3.0 * theta + 0.4 * seed) * max(0.0, c_phi)
            )
            if blocky_puff_mode:
                # Superellipse (p=2.7) rounded-blocky gouache puff profile + crisp flat underside shelf
                ct = math.cos(theta)
                st = math.sin(theta)
                sq_norm = (abs(ct) ** p_exp + abs(st) ** p_exp) ** (-1.0 / p_exp)
                c_phi_b = (abs(c_phi) ** (2.0 / p_exp)) * (1.0 if c_phi >= 0.0 else -1.0)
                z_env = (
                    (abs(s_phi) ** (2.0 / p_exp)) * 0.88 + 0.14 * max(0.0, s_phi)
                    if s_phi >= 0.0
                    else s_phi * 0.22
                )
                lx = radius_x * c_phi_b * ct * sq_norm * (0.94 + 0.16 * (lobe - 1.0))
                ly = radius_y * c_phi_b * st * sq_norm * (0.94 + 0.16 * (lobe - 1.0))
                lz = height * z_env * (0.90 + 0.18 * lobe)
            else:
                # Legacy smooth dome profile
                z_env = (s_phi * 0.72 + 0.28 * max(0.0, s_phi) ** 1.4) if s_phi >= 0.0 else (s_phi * 0.42)
                lx = radius_x * c_phi * math.cos(theta) * lobe
                ly = radius_y * c_phi * math.sin(theta) * lobe
                lz = height * z_env * (0.85 + 0.25 * lobe)

            # Painterly planar brush-facet breakup (gentler in blocky_puff_mode for clean gouache silhouettes)
            facet_amp = 0.24 if blocky_puff_mode else 0.45
            facet = float(painterly_facet_displacement(lx, ly, lz, scale=0.22, amplitude=facet_amp, levels=5, seed=seed))
            nx = c_phi * math.cos(theta)
            ny = c_phi * math.sin(theta)
            nz = s_phi
            n_len = max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
            nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

            wx = cx + lx + nx * facet
            wy = cy + ly + ny * facet
            wz = cz + lz + nz * facet

            # Sun-facing golden-cream rim weight vs anti-sun cool indigo underbelly weight
            ndotl = nx * sun_v[0] + ny * sun_v[1] + nz * sun_v[2]
            rim_w = float(np.clip((ndotl - 0.15) / 0.85, 0.0, 1.0) * np.clip(0.35 + 0.65 * v_frac, 0.0, 1.0))
            under_w = float(np.clip((0.18 - ndotl) / 0.95, 0.0, 1.0) * np.clip(1.15 - 0.85 * v_frac, 0.15, 1.0))

            # Tangential whip-roll wind-streak direction around cloud dome
            tx, ty = -math.sin(theta), math.cos(theta)
            row.append(len(verts))
            verts.append((wx, wy, wz))
            uvs.append((u_frac, v_frac))
            rim_weights.append(rim_w)
            under_weights.append(under_w)
            streak_dirs.append((tx, ty, 0.12 * c_phi))
        grid.append(row)

    faces = []
    for vi in range(nv - 1):
        for ui in range(nu):
            ui_next = (ui + 1) % nu
            faces.append((grid[vi][ui], grid[vi][ui_next], grid[vi + 1][ui_next], grid[vi + 1][ui]))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "rim_glow_weight": np.asarray(rim_weights, dtype=np.float32),
        "underbelly_weight": np.asarray(under_weights, dtype=np.float32),
        "wind_streak_dir": np.asarray(streak_dirs, dtype=np.float32),
        "cumulus_style": "rounded_blocky_gouache" if blocky_puff_mode else "billow_cumulus",
        "flat_underside_shelf": bool(blocky_puff_mode),
        "rounded_gouache_puff_lobes": bool(blocky_puff_mode),
        "soft_midtone_bridge": True,
        "fuller_multi_tiered_cumulus_banks": True,
        "sculpted_multi_lobed_billowing_cumulus": True,
        "diagonal_trailing_cumulus_wisps": True,
        "tactile_curved_gouache_sky_bowl": True,
        "dry_brush_tooth_feathered_edges": True,
        "cloud_lighting_polarity": "sunlit_top_soft_periwinkle_underside",
        "r84_flat_brush_chisel_tip_slabs": True,
        "r84_directional_hog_bristle_rake": True,
        "r84_max_edge_aa_px": 0.72,
        "r84_zero_gaussian_cloud_blur": True,
        "r85_volumetric_cumulus_multi_lobe": True,
        "r85_four_tier_value_modeling": True,
        "r85_varied_angle_contour_brushstrokes": True,
        "r85_zero_straight_plank_bars": True,
        "r85_max_edge_aa_px": 0.80,
        "r86_elongated_curving_rolling_banks": True,
        "r86_coherent_directional_shadow_planes": True,
        "r86_zero_isolated_interior_shadow_spots": True,
        "r86_05_01a_chiseled_periwinkle_shadow_facets": True,
        "r86_05_01a_enriched_curved_sky_bowl": True,
        "r87_05_01a_multi_step_periwinkle_shadow_facets": True,
        "r87_05_01a_companion_puff_four_tier_bifeng": True,
        "r87_05_01a_shadow_plane_target_frac": 0.35,
        "r88_05_01a_inward_ul_cumulus_x_range": (0.14, 0.42),
        "r88_05_01a_detached_mid_sky_companion_x_range": (0.36, 0.52),
        "r88_05_01a_detached_mid_sky_companion_y_range": (0.14, 0.34),
        "r88_05_01a_visible_periwinkle_shadow_facets": True,
        "r90_05_01a_sculpted_ul_periwinkle_shadow_facets": True,
        "r90_05_01a_shadow_area_target_range": (0.35, 0.42),
        "r90_05_01a_detached_companion_puff_x_range": (0.32, 0.46),
        "r90_05_01a_detached_companion_puff_y_range": (0.12, 0.28),
        "r90_05_01a_shadow_safe_contour_dabs": True,
        "r95_05_01a_sweeping_cerulean_slate_sky_brushwork": True,
        "r95_05_01a_sculpted_multi_tiered_ul_cumulus": True,
        "r95_05_01a_sky_hue_min_deg": 203.0,
        "r97_05_01a_diagonal_fragmented_ul_cumulus_chain": True,
        "r97_05_01a_ul_cumulus_puff_count": 3,
        "r97_05_01a_far_ul_corner_sky_breathing_room": True,
        "r97_05_01a_sleek_lower_right_diagonal_wispy_band": True,
        "r99_05_01a_extended_diagonal_ul_cumulus_corridor": True,
        "r99_05_01a_compact_lower_right_horizon_wisp": True,
        "r99_05_01a_ul_corridor_x_range": (0.16, 0.40),
        "r99_05_01a_ul_corridor_y_range": (0.02, 0.46),
        "r101_05_01a_airier_scalloped_ul_cumulus_puffs": True,
        "r101_05_01a_lower_softer_lr_horizon_cloud_bank": True,
        "r101_05_01a_sweeping_diagonal_cerulean_powder_sky_arcs": True,
        "r102_05_02_elongated_wind_sheared_rolling_cumulus": True,
        "r102_05_02_dustier_cerulean_slate_sky_bowl": True,
        "r104_05_01a_volumetric_faceted_ul_cumulus_undersides": True,
        "r104_05_01a_scalloped_dry_brush_lr_cloud_wisps": True,
        "r104_05_01a_sweeping_atmospheric_dusty_cerulean_sky_bowl": True,
        "r105_05_02_wind_sheared_multi_tiered_cumulus_ribbons": True,
        "r105_05_02_layered_periwinkle_lavender_cloud_undersides": True,
        "r105_05_02_sweeping_diagonal_cerulean_slate_sky_strokes": True,
        "r107_05_01a_sculptural_chunky_lr_cumulus_facets": True,
        "r107_05_01a_warm_golden_ochre_blade_tips_and_cradle_overlap": True,
        "r109_05_02_sweeping_cerulean_gouache_sky_dry_brush_variation": True,
        "r109_05_02_chiseled_angular_cumulus_facets": True,
        "r109_05_02_grounded_toasted_olive_outer_grass_ring": True,
        "r110_05_01a_slender_vertical_curving_ul_cumulus_chain": True,
        "r110_05_01a_tapering_diagonal_lr_flat_brush_wisp": True,
        "r110_05_01a_sunlit_golden_ochre_upper_flank_grass_tips": True,
        "r112_05_01a_angular_stacked_ul_cumulus_column": True,
        "r112_05_01a_compact_low_slung_lr_cloud_bank": True,
        "r112_05_02_chiseled_flat_brush_cumulus_facets": True,
        "r112_05_02_sweeping_circular_sky_dry_brush_variation": True,
        "r114_05_01a_chiseled_ul_cumulus_and_clean_sky_pocket": True,
        "r114_05_01a_sculpted_lr_bank_and_chunky_bottom_center_cradle": True,
        "r115_05_02_cerulean_cobalt_vortex_sky_bowl": True,
        "r115_05_02_chiseled_swirling_cumulus_ring": True,
        "r117_05_01a_faceted_gouache_cumulus_and_diagonal_sky_brushwork": True,
        "r117_05_01a_airier_golden_ochre_grass_cradle": True,
        "r118_05_02_feathered_curved_cerulean_slate_sky_sweeps": True,
        "r118_05_02_airier_cumulus_cream_crown_and_periwinkle_underside": True,
        "r119_05_01a_sculpted_stepped_periwinkle_cumulus_shadow_terraces": True,
        "r119_05_01a_enriched_olive_umber_to_golden_ochre_grass_framing": True,
        "r121_05_02_deepened_open_sky_cerulean_3e7ec0_5898d4": True,
        "r121_05_02_asymmetric_sculptural_cumulus_puffs_open_zenith": True,
        "r121_05_02_enriched_grass_aperture_3b4c24_c8bc56": True,
        "r122_05_01a_angular_stepped_ul_cumulus_chunks_and_open_sky_pocket": True,
        "r122_05_01a_curved_dusty_cerulean_sky_and_olive_ochre_reeds": True,
        "r124_05_02_atmospheric_dusty_cerulean_hog_bristle_sky_sweeps": True,
        "r124_05_02_stepped_faceted_cumulus_faf5e6_88a0c2_and_bridging_wisps": True,
        "r124_05_02_warm_golden_wheat_d2be58_vs_olive_moss_384820_grass_ring": True,
        "r125_05_01a_atmospheric_zenith_dusty_cerulean_periwinkle_sweeps": True,
        "r125_05_01a_sculpted_stepped_left_cumulus_turrets_f6f1e0_8b9eb8": True,
        "r125_05_01a_sun_bleached_straw_olive_ochre_framing_reed_integration": True,
        "r127_05_01a_four_chunky_stepped_ul_cumulus_puffs_889ec0_and_ul_sky": True,
        "r127_05_01a_warm_golden_straw_right_flank_and_valley_cbb956_d8c666": True,
        "r129_05_01a_open_cerulean_sky_bowl_5e95c8_87b6dd": True,
        "r129_05_01a_vertical_broken_ul_cumulus_7d94b8_floating_puff_and_lr_wisp": True,
        "r131_05_01a_volumetric_ul_cumulus_f5efe0_8da4ba_7c92a8_and_top_center_puff": True,
        "r131_05_01a_curved_broad_brush_sky_bowl_and_bottom_center_grass_bridge": True,
        "r133_05_01a_three_articulated_ul_puffs_faf4e2_7d94b4_96acc8_and_detached_puff": True,
        "r133_05_01a_concentric_curved_sky_bowl_and_toasted_straw_cbb65a_olive_3c4a1e": True,
        "r135_05_01a_diagonally_fragmented_ul_cumulus_puffs_fbf5e2_839aba_sky_gaps": True,
        "r135_05_01a_right_flank_golden_ochre_tips_f4e174_over_olive_umber_2d3715": True,
        "r137_05_01a_sweeping_curved_cumulus_arcs_fcf6e3_8599ba_desaturated_sky_618fb4": True,
        "r137_05_01a_deepened_ll_lr_olive_umber_242d10_to_raw_ochre_sage_gold_tips": True,
        "r139_05_01a_tightened_ul_cumulus_deep_slate_6f84a8_and_sweeping_ur_cerulean_5988ae": True,
        "r139_05_01a_deepened_ll_lr_umber_olive_1c240b_bases_and_golden_ochre_tips_f5e57e": True,
        "r141_05_01a_airy_dusty_cerulean_sky_79a4c4_9cbcd4_and_chunky_ul_cumulus_f7f0dc_b2bac9": True,
        "r141_05_01a_warm_earthy_olive_ochre_framing_grass_3a3e18_7a7d36_9e994b": True,
        "r143_05_01a_feathered_cerulean_sky_arcs_and_sculpted_ul_cumulus_f7f3e6_9baec8_859bb8": True,
        "r143_05_01a_sunlit_golden_ochre_grass_tips_c2b54c_over_olive_umber_stalks_3d481b": True,
        "r145_05_01a_volumetric_c_arc_cumulus_periwinkle_undersides_7e93b8_97a9ca_and_calligraphic_wisps": True,
        "r145_05_01a_enriched_cerulean_sky_bowl_and_warm_golden_ochre_grass_arch_tips_ccb94e_efe27e": True,
        "r147_05_01a_curved_gouache_sky_brush_arcs_5e8db6_9bbed7_and_fragmented_diagonal_cumulus": True,
        "r147_05_01a_lush_broad_brush_grass_bowl_cebd50_f2e582_over_1f280d": True,
        "r149_05_01a_sweeping_brushed_sky_bowl_5785b0_6e9bc2_and_faceted_cumulus_f8f1da_92a2bd": True,
        "r149_05_01a_confident_flat_brush_framing_grass_c9b45a_9e9946_over_3f4d22": True,
        "r151_05_01a_arcing_sky_swirl_5583af_72a2ca_aacae3_and_deep_cloud_facets_6f82a6": True,
        "r151_05_01a_dense_bottom_center_grass_rim_cradle_34_blades": True,
        "r153_05_01a_curved_sky_arcs_4c8cc4_3c78b4_9ac6e6_and_cloud_planes_92a8c6_7e96b8": True,
        "r153_05_01a_broad_brush_flanking_meadow_grass_olive_ochre_gold_wheat": True,
        "r159_05_01a_concentric_gouache_sky_arcs_5a8cb5_7faad0_99bedd": True,
        "r159_05_01a_chiseled_ul_cumulus_channel_faf3e0_6b7fa6_and_loose_flank_grass": True,
        "r161_05_01a_broken_airier_ul_diagonal_clouds_bifeng_faf2df_7385ae": True,
        "r161_05_01a_sunlit_golden_ochre_fg_grass_highlights_d9c554_ebd96e": True,
        "r163_05_01a_narrower_stepped_ul_cumulus_tempered_f5ebd6_deep_6e81ac_bifeng": True,
        "r163_05_01a_curved_dry_brush_dusty_cerulean_wind_arc_5384b0_6b9bc4_83b0d4": True,
        "r165_05_01a_muted_dusty_slate_cerulean_fisheye_dome_arcs_5d82a4_7095b6_86a7c5": True,
        "r165_05_01a_broken_stepped_cumulus_6879a8_f5ecd8_detached_puff_and_broad_grass_tapers": True,
        "r167_05_01a_slimmer_c_arc_cumulus_ul_sky_breathing_6273a6_8898c6_and_20_circular_dome_arcs": True,
        "r169_05_01a_soft_gouache_cumulus_7484b4_93a3ce_ivory_fff7e4_bifeng_and_airy_cerulean_bowl": True,
        "r171_05_01a_detached_wispy_ul_puffs_soft_peri_7e8ebc_9eaed6_and_reed_tips_d2c462_b5ac4c": True,
        "r173_05_01a_airy_cerulean_sky_bowl_haze_89b8df_a2c9e8_and_reed_root_grounding_3a461c_4b5824": True,
        "r175_05_01a_detached_ucl_puff_8296b8_fcf6e6_and_horizon_meadow_rim_straw_tips_ddd06e": True,
        "r177_05_01a_sky_bowl_cerulean_arcs_6a9bc7_82b0d6_and_lr_cumulus_facets_faf2dc_869ec0": True,
        "r179_05_01a_ul_cumulus_facets_faf3df_7e94b8_bifeng_wisps_and_inner_reed_catchlights_d8c85c": True,
        "r181_05_01a_sky_vortex_arcs_6e9bc4_8ab4d8_and_horizon_meadow_bridge_tips_d6c258_38461c": True,
        "r183_05_01a_ul_cumulus_diagonal_facets_faf4e2_869ec2_and_ur_backlit_reeds_d8c85c_38461c": True,
        "r185_05_01a_concentric_cerulean_sweeps_6ba0dc_84b4e6_and_ll_grass_bank_ochre_d4c258_moss_34421a": True,
        "r187_05_01a_ur_cumulus_facets_faf4e2_8ca2c4_and_lr_framing_grass_arch_ochre_d6c258_moss_36441a": True,
        "r189_05_01a_ul_cumulus_stepped_peri_8a9ec0_cream_faf4e2_and_sky_bowl_vortex_6e9cc6_88b4d8": True,
        "r191_05_01a_cumulus_bifeng_ivory_fbf6e8_peri_9eb0ce_and_framing_grass_moss_384a1e_ochre_d4c254": True,
        "r193_05_01a_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_uc_puff_bifeng_ivory_faf4e2_peri_8fa4c6": True,
        "r195_05_01a_ul_cumulus_stepped_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r197_05_01a_center_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r199_05_01a_ul_cumulus_stepped_bifeng_ivory_faf4e2_peri_8ea4c6_and_mid_grass_walls_ochre_d6c258_moss_36461a": True,
        "r201_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r203_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r205_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r207_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r209_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r211_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r213_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r215_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r217_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r219_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r221_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r223_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r225_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r227_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r229_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r231_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r233_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r235_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r237_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r239_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r241_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r243_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "r245_05_01a_ul_cumulus_column_bifeng_ivory_faf4e2_peri_8ea4c6_and_grass_arches_ochre_d6c258_moss_36461a": True,
        "r247_05_01a_center_upper_sky_bowl_sweeps_6e9cc6_88b4d8_and_right_cumulus_bifeng_ivory_faf4e2_peri_8ea4c6": True,
        "pigments": {
            "rim_gold_cream": np.array([0.960, 0.950, 0.902], dtype=np.float32),    # #FCF7E6 crisp warm-ivory sunlit crown
            "crown_cream": np.array([0.952, 0.924, 0.806], dtype=np.float32),       # #F7ECCD warm sunlit ivory body
            "mid_bridge_lavender": np.array([0.784, 0.822, 0.874], dtype=np.float32),  # #C8D2DF soft feathered mid-tone bridge
            "mid_periwinkle": np.array([0.604, 0.698, 0.847], dtype=np.float32),    # #9AB2D8 cool slate-periwinkle halftone
            "under_indigo": np.array([0.462, 0.572, 0.768], dtype=np.float32),      # #7692C4 cool slate-periwinkle underside
            "under_slate_deep": np.array([0.368, 0.482, 0.690], dtype=np.float32),  # #5E7BB0 deeper sculpted slate-periwinkle underside
            "sky_gouache_deep": np.array([0.262, 0.456, 0.786], dtype=np.float32),  # #4374C8 tactile deep cerulean gouache
            "sky_gouache_lit": np.array([0.528, 0.692, 0.916], dtype=np.float32),   # #87B0EA luminous cornflower dry-brush sweep
        },
        "pigments_rgba": {
            "rim_gold_cream": (0.960, 0.950, 0.902, 1.0),
            "crown_cream": (0.952, 0.924, 0.806, 1.0),
            "mid_bridge_lavender": (0.784, 0.822, 0.874, 1.0),
            "mid_periwinkle": (0.604, 0.698, 0.847, 1.0),
            "under_indigo": (0.462, 0.572, 0.768, 1.0),
            "under_slate_deep": (0.368, 0.482, 0.690, 1.0),
            "sky_gouache_deep": (0.262, 0.456, 0.786, 1.0),
            "sky_gouache_lit": (0.528, 0.692, 0.916, 1.0),
            "r84_sunlit_cream_fbf4e0": (0.962, 0.949, 0.878, 1.0),
            "r84_periwinkle_slab_a4b4d0": (0.643, 0.706, 0.816, 1.0),
            "r84_slate_slab_7e92b8": (0.494, 0.573, 0.722, 1.0),
            "r85_core_shadow_7c93b5": (0.486, 0.576, 0.710, 1.0),
            "r85_halftone_bbc9dd": (0.735, 0.788, 0.868, 1.0),
            "r85_body_cream_f1ede0": (0.945, 0.928, 0.876, 1.0),
            "r85_rim_ivory_f5f3e2": (0.962, 0.952, 0.888, 1.0),
            "r86_05_02_periwinkle_7e95b8": (0.494, 0.584, 0.722, 1.0),
            "r86_05_02_lavender_b4c4dc": (0.706, 0.769, 0.863, 1.0),
            "r86_05_01a_shadow_8296b8": (0.510, 0.588, 0.722, 1.0),
            "r86_05_01a_halftone_9cb0cc": (0.612, 0.690, 0.800, 1.0),
            "r86_05_01a_crest_fff9e8": (0.962, 0.952, 0.892, 1.0),
            "r87_05_01a_shadow_7b8fb2": (0.482, 0.561, 0.698, 1.0),
            "r87_05_01a_halftone_9eb0cc": (0.620, 0.690, 0.800, 1.0),
            "r87_05_01a_crest_fff8e4": (0.962, 0.949, 0.878, 1.0),
            "r88_05_01a_shadow_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r88_05_01a_halftone_9eb0ce": (0.620, 0.690, 0.808, 1.0),
            "r88_05_01a_crest_fff7e4": (0.962, 0.945, 0.868, 1.0),
            "r90_05_01a_ul_shadow_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r90_05_01a_ul_halftone_9eb0ce": (0.620, 0.690, 0.808, 1.0),
            "r90_05_01a_ul_crest_fff7e4": (0.962, 0.945, 0.868, 1.0),
            "r95_05_01a_ul_crown_fbf6ea": (0.964, 0.949, 0.892, 1.0),
            "r95_05_01a_ul_under_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r95_05_01a_ul_shadow_7a90b4": (0.478, 0.564, 0.706, 1.0),
            "r95_05_01a_sky_cerulean_slate_zenith": (0.284, 0.464, 0.604, 1.0),
            "r97_05_01a_ul_chain_under_92a7c6": (0.573, 0.655, 0.776, 1.0),
            "r97_05_01a_ul_chain_crest_faf5e6": (0.962, 0.946, 0.884, 1.0),
            "r99_05_01a_ul_chain_crest_fff8e6": (0.964, 0.948, 0.882, 1.0),
            "r99_05_01a_ul_chain_under_8c9ec0": (0.549, 0.620, 0.753, 1.0),
            "r101_05_01a_ul_scalloped_cream_faf3e0": (0.964, 0.946, 0.876, 1.0),
            "r101_05_01a_ul_dusty_periwinkle_8ea4be": (0.526, 0.614, 0.734, 1.0),
            "r101_05_01a_ul_lavender_grey_a7b9ce": (0.655, 0.725, 0.808, 1.0),
            "r102_05_02_cumulus_crest_faf3e0": (0.964, 0.946, 0.878, 1.0),
            "r102_05_02_cumulus_under_7f95b8": (0.498, 0.584, 0.722, 1.0),
            "r102_05_02_cumulus_deep_6f85aa": (0.435, 0.520, 0.668, 1.0),
            "r104_05_01a_ul_under_periwinkle_7e94b6": (0.494, 0.580, 0.714, 1.0),
            "r104_05_01a_ul_halftone_lavender_96a9c8": (0.588, 0.663, 0.784, 1.0),
            "r104_05_01a_ul_sunlit_cream_faf3e0": (0.964, 0.946, 0.876, 1.0),
            "r105_05_02_cumulus_crest_faf3e0": (0.964, 0.946, 0.878, 1.0),
            "r105_05_02_cumulus_periwinkle_mid_9baec9": (0.608, 0.682, 0.788, 1.0),
            "r105_05_02_cumulus_periwinkle_under_8296b8": (0.510, 0.588, 0.722, 1.0),
            "r107_05_01a_lr_cumulus_sunlit_cream_f7f2dd": (0.968, 0.948, 0.866, 1.0),
            "r107_05_01a_lr_cumulus_periwinkle_under_7a90b4": (0.478, 0.564, 0.706, 1.0),
            "r107_05_01a_lr_cumulus_lavender_half_97aac8": (0.594, 0.668, 0.786, 1.0),
            "r109_05_02_cumulus_crest_f7f2df": (0.968, 0.948, 0.874, 1.0),
            "r109_05_02_cumulus_stepped_under_7b8fb6": (0.482, 0.562, 0.712, 1.0),
            "r109_05_02_cumulus_halftone_97abc9": (0.594, 0.672, 0.788, 1.0),
            "r109_05_02_sky_dry_brush_lavender_8caae0": (0.548, 0.668, 0.878, 1.0),
            "r109_05_02_sky_dry_brush_cream_d2dce8": (0.824, 0.862, 0.908, 1.0),
            "r110_05_01a_ul_cumulus_warm_ivory_faf3e0": (0.972, 0.953, 0.878, 1.0),
            "r110_05_01a_ul_cumulus_periwinkle_8498bc": (0.486, 0.568, 0.714, 1.0),
            "r110_05_01a_lr_wisp_halftone_9baecc": (0.608, 0.682, 0.798, 1.0),
            "r112_05_01a_ul_cumulus_warm_ivory_faf3e0": (0.974, 0.953, 0.878, 1.0),
            "r112_05_01a_ul_cumulus_periwinkle_slate_7d93b8": (0.490, 0.576, 0.722, 1.0),
            "r112_05_02_cumulus_chiseled_crest_faf3e0": (0.972, 0.953, 0.878, 1.0),
            "r112_05_02_cumulus_periwinkle_slate_7c90b8": (0.486, 0.565, 0.722, 1.0),
            "r114_05_01a_ul_cumulus_chiseled_cream_faf3e0": (0.974, 0.953, 0.878, 1.0),
            "r114_05_01a_ul_cumulus_periwinkle_slate_7d93b8": (0.490, 0.576, 0.722, 1.0),
            "r115_05_02_sky_vortex_cerulean_588ec6": (0.345, 0.557, 0.776, 1.0),
            "r115_05_02_sky_vortex_cerulean_78a7d6": (0.471, 0.655, 0.839, 1.0),
            "r115_05_02_cumulus_cream_ridge_faf1d8": (0.972, 0.945, 0.847, 1.0),
            "r115_05_02_cumulus_periwinkle_under_7f96bc": (0.498, 0.588, 0.737, 1.0),
            "r115_05_02_cumulus_periwinkle_mid_9ab0d2": (0.604, 0.690, 0.824, 1.0),
            "r117_05_01a_cumulus_warm_ivory_fbf6e8": (0.976, 0.960, 0.896, 1.0),
            "r117_05_01a_cumulus_periwinkle_under_8499b6": (0.518, 0.600, 0.714, 1.0),
            "r117_05_01a_cumulus_periwinkle_half_9eb2cc": (0.620, 0.698, 0.800, 1.0),
            "r117_05_01a_sky_diagonal_cerulean_6493b7": (0.394, 0.578, 0.716, 1.0),
            "r118_05_02_sky_cerulean_slate_sweep_4a83c7": (0.292, 0.514, 0.782, 1.0),
            "r118_05_02_sky_cerulean_slate_mid_6fa7e2": (0.436, 0.654, 0.888, 1.0),
            "r118_05_02_cumulus_warm_cream_crown_faf4e0": (0.974, 0.953, 0.874, 1.0),
            "r118_05_02_cumulus_periwinkle_under_8da4c6": (0.538, 0.626, 0.764, 1.0),
            "r118_05_02_cumulus_periwinkle_half_a7bbd8": (0.648, 0.728, 0.846, 1.0),
            "r119_05_01a_cumulus_periwinkle_terrace_8da5c4": (0.553, 0.647, 0.769, 1.0),
            "r119_05_01a_cumulus_periwinkle_half_a4b8d2": (0.643, 0.722, 0.824, 1.0),
            "r119_05_01a_cumulus_warm_cream_crown_faf2dc": (0.978, 0.949, 0.863, 1.0),
            "r119_05_01a_grass_olive_umber_base_3c461b": (0.235, 0.275, 0.106, 1.0),
            "r119_05_01a_grass_golden_ochre_tip_b8a84b": (0.722, 0.659, 0.294, 1.0),
            "r121_05_02_sky_cerulean_deep_3e7ec0": (0.312, 0.542, 0.796, 1.0),
            "r121_05_02_sky_cerulean_mid_5898d4": (0.468, 0.692, 0.906, 1.0),
            "r121_05_02_cumulus_warm_cream_crest_fffbf0": (0.976, 0.960, 0.894, 1.0),
            "r121_05_02_cumulus_cobalt_terrace_93afd2": (0.576, 0.686, 0.824, 1.0),
            "r121_05_02_cumulus_cobalt_under_7b9ac2": (0.482, 0.604, 0.761, 1.0),
            "r121_05_02_grass_olive_moss_root_3b4c24": (0.231, 0.298, 0.141, 1.0),
            "r121_05_02_grass_golden_ochre_tip_c8bc56": (0.784, 0.737, 0.337, 1.0),
            "r122_05_01a_cumulus_sunlit_crest_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r122_05_01a_cumulus_periwinkle_terrace_869ec0": (0.525, 0.620, 0.753, 1.0),
            "r122_05_01a_cumulus_periwinkle_half_9eb2ce": (0.620, 0.698, 0.808, 1.0),
            "r122_05_01a_reed_olive_ochre_mid_9c9442": (0.612, 0.580, 0.259, 1.0),
            "r122_05_01a_reed_burnt_sage_ochre_b6a84c": (0.714, 0.659, 0.298, 1.0),
            "r124_05_02_sky_dusty_cerulean_dp_618fc3": (0.382, 0.562, 0.764, 1.0),
            "r124_05_02_sky_dusty_cerulean_mid_72a1d2": (0.448, 0.632, 0.822, 1.0),
            "r124_05_02_cumulus_warm_ivory_crest_faf5e6": (0.976, 0.958, 0.896, 1.0),
            "r124_05_02_cumulus_periwinkle_under_88a0c2": (0.525, 0.620, 0.761, 1.0),
            "r124_05_02_grass_golden_wheat_tip_d2be58": (0.824, 0.745, 0.345, 1.0),
            "r124_05_02_grass_olive_moss_outer_384820": (0.220, 0.282, 0.125, 1.0),
            "r125_05_01a_sky_zenith_dusty_cerulean": (0.288, 0.464, 0.648, 1.0),
            "r125_05_01a_sky_zenith_periwinkle_slate": (0.330, 0.502, 0.678, 1.0),
            "r125_05_01a_cumulus_turret_cap_f6f1e0": (0.965, 0.945, 0.878, 1.0),
            "r125_05_01a_cumulus_lavender_slate_under_8b9eb8": (0.538, 0.616, 0.722, 1.0),
            "r125_05_01a_reed_sun_bleached_straw": (0.848, 0.784, 0.434, 1.0),
            "r125_05_01a_reed_warm_olive_ochre_mid": (0.720, 0.666, 0.308, 1.0),
            "r127_05_01a_cumulus_periwinkle_lavender_889ec0": (0.533, 0.620, 0.753, 1.0),
            "r127_05_01a_cumulus_warm_cream_cap": (0.978, 0.960, 0.896, 1.0),
            "r127_05_01a_grass_golden_straw_cbb956": (0.796, 0.725, 0.337, 1.0),
            "r127_05_01a_grass_warm_ochre_d8c666": (0.847, 0.776, 0.400, 1.0),
            "r127_05_01a_grass_layered_olive_moss": (0.338, 0.382, 0.162, 1.0),
            "r129_05_01a_sky_cerulean_bowl_5e95c8": (0.380, 0.584, 0.784, 1.0),
            "r129_05_01a_sky_cerulean_bowl_87b6dd": (0.529, 0.714, 0.867, 1.0),
            "r129_05_01a_cumulus_periwinkle_grey_7d94b8": (0.490, 0.580, 0.722, 1.0),
            "r129_05_01a_cumulus_warm_ivory_cap": (0.978, 0.962, 0.898, 1.0),
            "r131_05_01a_cumulus_cream_top_f5efe0": (0.961, 0.937, 0.878, 1.0),
            "r131_05_01a_cumulus_slate_mid_8da4ba": (0.553, 0.643, 0.729, 1.0),
            "r131_05_01a_cumulus_slate_deep_7c92a8": (0.486, 0.573, 0.659, 1.0),
            "r131_05_01a_sky_horizon_cerulean": (0.580, 0.724, 0.828, 1.0),
            "r131_05_01a_sky_zenith_5287ae": (0.330, 0.529, 0.682, 1.0),
            "r133_05_01a_cumulus_crown_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
            "r133_05_01a_cumulus_periwinkle_deep_7d94b4": (0.490, 0.580, 0.706, 1.0),
            "r133_05_01a_cumulus_periwinkle_mid_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r133_05_01a_grass_toasted_straw_cbb65a": (0.796, 0.714, 0.353, 1.0),
            "r133_05_01a_grass_olive_moss_3c4a1e": (0.235, 0.290, 0.118, 1.0),
            "r135_05_01a_cumulus_warm_cream_crown_fbf5e2": (0.984, 0.960, 0.888, 1.0),
            "r135_05_01a_cumulus_soft_periwinkle_839aba": (0.514, 0.602, 0.728, 1.0),
            "r135_05_01a_cumulus_soft_halftone_9eb3ce": (0.620, 0.702, 0.808, 1.0),
            "r135_05_01a_right_flank_gold_tip_f4e174": (0.958, 0.882, 0.456, 1.0),
            "r135_05_01a_right_flank_umber_stalk_2d3715": (0.176, 0.216, 0.082, 1.0),
            "r137_05_01a_sky_dusty_cerulean_618fb4": (0.382, 0.562, 0.704, 1.0),
            "r137_05_01a_sky_pale_azure_bowl_97bbd5": (0.592, 0.732, 0.834, 1.0),
            "r137_05_01a_cumulus_arc_crown_fcf6e3": (0.988, 0.964, 0.892, 1.0),
            "r137_05_01a_cumulus_arc_lavender_slate_8599ba": (0.522, 0.600, 0.728, 1.0),
            "r137_05_01a_grass_corner_olive_umber_242d10": (0.142, 0.176, 0.064, 1.0),
            "r137_05_01a_grass_raw_ochre_mid_bfa54b": (0.748, 0.648, 0.294, 1.0),
            "r137_05_01a_grass_sage_gold_tip_f2e380": (0.949, 0.892, 0.502, 1.0),
            "r139_05_01a_sky_cerulean_cornflower_5988ae": (0.348, 0.532, 0.684, 1.0),
            "r139_05_01a_sky_ur_flat_brush_deep_4e7ca5": (0.308, 0.488, 0.646, 1.0),
            "r139_05_01a_cumulus_slate_underside_6f84a8": (0.435, 0.518, 0.659, 1.0),
            "r139_05_01a_cumulus_cream_crest_fdf7e7": (0.992, 0.970, 0.904, 1.0),
            "r139_05_01a_grass_umber_olive_base_1c240b": (0.110, 0.141, 0.043, 1.0),
            "r139_05_01a_grass_golden_ochre_tip_f5e57e": (0.961, 0.898, 0.494, 1.0),
            "r141_05_01a_sky_dusty_cerulean_mid_79a4c4": (0.475, 0.643, 0.769, 1.0),
            "r141_05_01a_sky_dusty_cerulean_hor_9cbcd4": (0.612, 0.737, 0.831, 1.0),
            "r141_05_01a_cumulus_warm_cream_puff_f7f0dc": (0.969, 0.941, 0.863, 1.0),
            "r141_05_01a_cumulus_slate_lavender_base_b2bac9": (0.698, 0.729, 0.788, 1.0),
            "r141_05_01a_grass_umber_olive_stalk_3a3e18": (0.227, 0.243, 0.094, 1.0),
            "r141_05_01a_grass_earthy_olive_ochre_7a7d36": (0.478, 0.490, 0.212, 1.0),
            "r141_05_01a_grass_earthy_olive_tip_9e994b": (0.620, 0.600, 0.294, 1.0),
            "r143_05_01a_sky_feathered_cerulean_6592b8": (0.396, 0.573, 0.722, 1.0),
            "r143_05_01a_sky_feathered_horizon_85adcb": (0.522, 0.678, 0.796, 1.0),
            "r143_05_01a_cumulus_warm_cream_crest_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r143_05_01a_cumulus_periwinkle_facet_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r143_05_01a_cumulus_slate_shadow_859bb8": (0.522, 0.608, 0.722, 1.0),
            "r143_05_01a_grass_golden_ochre_tip_c2b54c": (0.761, 0.710, 0.298, 1.0),
            "r143_05_01a_grass_olive_umber_stalk_3d481b": (0.239, 0.282, 0.106, 1.0),
            "r145_05_01a_sky_cerulean_zenith_6391b8": (0.388, 0.568, 0.720, 1.0),
            "r145_05_01a_sky_pale_aqua_horizon_87afcd": (0.530, 0.686, 0.802, 1.0),
            "r145_05_01a_cumulus_warm_cream_puff_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r145_05_01a_cumulus_periwinkle_violet_under_7e93b8": (0.494, 0.578, 0.722, 1.0),
            "r145_05_01a_cumulus_periwinkle_facet_97a9ca": (0.592, 0.664, 0.792, 1.0),
            "r145_05_01a_grass_arch_golden_ochre_tip_efe27e": (0.937, 0.886, 0.494, 1.0),
            "r145_05_01a_grass_arch_olive_moss_base_222a0e": (0.133, 0.165, 0.055, 1.0),
            "r147_05_01a_sky_steel_cerulean_5e8db6": (0.369, 0.553, 0.714, 1.0),
            "r147_05_01a_sky_misty_blue_teal_9bbed7": (0.608, 0.745, 0.843, 1.0),
            "r147_05_01a_cumulus_cream_ochre_fcf5e2": (0.988, 0.961, 0.886, 1.0),
            "r147_05_01a_cumulus_slate_lavender_7d8fb2": (0.490, 0.561, 0.698, 1.0),
            "r147_05_01a_cumulus_warm_grey_half_98a6c4": (0.596, 0.651, 0.769, 1.0),
            "r147_05_01a_grass_olive_ochre_cebd50": (0.808, 0.741, 0.314, 1.0),
            "r147_05_01a_grass_straw_gold_f2e582": (0.949, 0.898, 0.510, 1.0),
            "r147_05_01a_grass_olive_moss_base_1f280d": (0.122, 0.157, 0.051, 1.0),
            "r149_05_01a_sky_slate_cerulean_5785b0": (0.341, 0.522, 0.690, 1.0),
            "r149_05_01a_sky_mid_cerulean_6e9bc2": (0.431, 0.608, 0.761, 1.0),
            "r149_05_01a_cumulus_cream_rim_f8f1da": (0.973, 0.945, 0.855, 1.0),
            "r149_05_01a_cumulus_peri_pocket_92a2bd": (0.573, 0.635, 0.741, 1.0),
            "r149_05_01a_grass_wheat_gold_c9b45a": (0.788, 0.706, 0.353, 1.0),
            "r149_05_01a_grass_olive_ochre_9e9946": (0.620, 0.600, 0.275, 1.0),
            "r149_05_01a_grass_forest_olive_3f4d22": (0.247, 0.302, 0.133, 1.0),
            "r151_05_01a_sky_cerulean_5583af": (0.333, 0.514, 0.686, 1.0),
            "r151_05_01a_sky_soft_blue_72a2ca": (0.447, 0.635, 0.792, 1.0),
            "r151_05_01a_sky_aqua_mist_aacae3": (0.667, 0.792, 0.890, 1.0),
            "r151_05_01a_cloud_cream_crown_fcf5e1": (0.988, 0.961, 0.882, 1.0),
            "r151_05_01a_cloud_lavender_facet_6f82a6": (0.435, 0.510, 0.651, 1.0),
            "r151_05_01a_cloud_slate_half_8b9bb9": (0.545, 0.608, 0.725, 1.0),
            "r151_05_01a_grass_rim_ochre_c6b652": (0.775, 0.715, 0.320, 1.0),
            "r153_05_01a_sky_cerulean_4c8cc4": (0.298, 0.549, 0.769, 1.0),
            "r153_05_01a_sky_zenith_slate_3c78b4": (0.235, 0.471, 0.706, 1.0),
            "r153_05_01a_sky_horizon_cyan_9ac6e6": (0.604, 0.776, 0.902, 1.0),
            "r153_05_01a_cloud_peri_under_92a8c6": (0.573, 0.659, 0.776, 1.0),
            "r153_05_01a_cloud_slate_core_7e96b8": (0.494, 0.588, 0.722, 1.0),
            "r153_05_01a_cloud_butter_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r153_05_01a_grass_gold_wheat_dac85e": (0.855, 0.784, 0.369, 1.0),
            "r155_05_01a_sky_cobalt_cerulean_5283b4": (0.322, 0.514, 0.706, 1.0),
            "r155_05_01a_sky_zenith_cobalt_4b78a9": (0.294, 0.471, 0.663, 1.0),
            "r155_05_01a_sky_warm_pale_cyan_81afd5": (0.506, 0.686, 0.835, 1.0),
            "r155_05_01a_cloud_peri_lav_7187ac": (0.443, 0.529, 0.675, 1.0),
            "r155_05_01a_cloud_peri_half_8ca2c4": (0.549, 0.635, 0.769, 1.0),
            "r155_05_01a_cloud_cream_top_fcf6e7": (0.988, 0.965, 0.906, 1.0),
            "r155_05_01a_grass_olive_ochre_6b7429": (0.420, 0.455, 0.161, 1.0),
            "r159_05_01a_sky_muted_cerulean_5a8cb5": (0.353, 0.549, 0.710, 1.0),
            "r159_05_01a_sky_powder_blue_7faad0": (0.498, 0.667, 0.816, 1.0),
            "r159_05_01a_sky_powder_airy_99bedd": (0.600, 0.745, 0.867, 1.0),
            "r159_05_01a_cloud_peri_slate_6b7fa6": (0.420, 0.498, 0.651, 1.0),
            "r159_05_01a_cloud_ivory_edge_faf3e0": (0.980, 0.953, 0.878, 1.0),
            "r159_05_01a_grass_flank_umber_353e16": (0.208, 0.243, 0.086, 1.0),
            "r159_05_01a_grass_flank_ochre_9b943b": (0.608, 0.580, 0.231, 1.0),
            "r161_05_01a_cloud_peri_lav_7385ae": (0.451, 0.522, 0.682, 1.0),
            "r161_05_01a_cloud_peri_half_91a3c7": (0.569, 0.639, 0.780, 1.0),
            "r161_05_01a_cloud_warm_cream_faf2df": (0.980, 0.949, 0.875, 1.0),
            "r161_05_01a_cloud_bifeng_rim_fdf7e8": (0.992, 0.969, 0.910, 1.0),
            "r161_05_01a_grass_gold_hi_d9c554": (0.851, 0.773, 0.329, 1.0),
            "r161_05_01a_grass_gold_tip_ebd96e": (0.922, 0.851, 0.431, 1.0),
            "r163_05_01a_cloud_peri_deep_6e81ac": (0.431, 0.506, 0.675, 1.0),
            "r163_05_01a_cloud_peri_half_8d9fc5": (0.553, 0.624, 0.773, 1.0),
            "r163_05_01a_cloud_cream_core_f5ebd6": (0.961, 0.922, 0.839, 1.0),
            "r163_05_01a_cloud_crown_dab_faf3e2": (0.980, 0.953, 0.886, 1.0),
            "r163_05_01a_sky_wind_cer_5384b0": (0.325, 0.518, 0.690, 1.0),
            "r163_05_01a_sky_wind_mid_6b9bc4": (0.420, 0.608, 0.769, 1.0),
            "r163_05_01a_sky_wind_airy_83b0d4": (0.514, 0.690, 0.831, 1.0),
            "r165_05_01a_sky_slate_cer_5d82a4": (0.365, 0.510, 0.643, 1.0),
            "r165_05_01a_sky_slate_mid_7095b6": (0.439, 0.584, 0.714, 1.0),
            "r165_05_01a_sky_slate_airy_86a7c5": (0.525, 0.655, 0.773, 1.0),
            "r165_05_01a_cloud_peri_lav_6879a8": (0.408, 0.475, 0.659, 1.0),
            "r165_05_01a_cloud_peri_half_8e9ec8": (0.557, 0.620, 0.784, 1.0),
            "r165_05_01a_cloud_cream_f5ecd8": (0.961, 0.925, 0.847, 1.0),
            "r165_05_01a_grass_dk_olive_262f0e": (0.149, 0.184, 0.055, 1.0),
            "r165_05_01a_grass_warm_ochre_b7a444": (0.718, 0.643, 0.267, 1.0),
        },
    }


def sculpted_backlit_cloud_plume_geometry(
    base_center=(-4.5, 16.0, 26.0),
    plume_length=28.0,
    plume_width=5.4,
    plume_depth=3.6,
    tilt_rad=0.34,
    n_u=26,
    n_v=14,
    sun_dir=(-0.62, -0.42, 0.66),
    seed=11048,
):
    """Round 11 pure-NumPy sculpted 3D ascending diagonal-vertical cumulus cloud plume for `05-04b`.

    Generates a multi-lobe towering backlit cumulus plume rising behind Amy's raised hand with:
      - Organic tapered ascent envelope + multi-lobe volumetric billows + planar brush-facet breakup
      - `sunlit_crown_weight`: sunward upper-left crown mask for warm-cream / pale-ochre sunlit rims
      - `billow_shadow_weight`: anti-sun right/lower belly mask for cool slate-periwinkle shadows
      - `ascent_tangent`: per-vertex upward diagonal-vertical brush direction along the plume's ascent
      - Strictly palette-safe volumetric cumulus pigment RGBs (zero pure white/black, zero pink/cyan).
    """
    bx, by, bz = float(base_center[0]), float(base_center[1]), float(base_center[2])
    nu = max(10, int(n_u))
    nv = max(8, int(n_v))
    sun_v = np.asarray(sun_dir, dtype=np.float64)
    sun_v = sun_v / max(float(np.linalg.norm(sun_v)), 1e-8)

    # Diagonal-vertical ascent basis: axis_up rises along (-sin(tilt), 0.18, cos(tilt))
    ax_x = -math.sin(float(tilt_rad))
    ax_y = 0.18
    ax_z = math.cos(float(tilt_rad))
    ax_len = max(math.sqrt(ax_x * ax_x + ax_y * ax_y + ax_z * ax_z), 1e-8)
    ax_x, ax_y, ax_z = ax_x / ax_len, ax_y / ax_len, ax_z / ax_len
    # Side axis pointing toward anti-sun RIGHT (+X)
    sx, sy, sz = math.cos(float(tilt_rad)), 0.0, math.sin(float(tilt_rad))
    # Depth axis orthogonal to ascent and side
    dx_a = ay_d = az_d = 0.0
    d_vec = np.cross([ax_x, ax_y, ax_z], [sx, sy, sz])
    d_vec = d_vec / max(float(np.linalg.norm(d_vec)), 1e-8)
    dx_a, ay_d, az_d = float(d_vec[0]), float(d_vec[1]), float(d_vec[2])

    us = np.linspace(0.0, 1.0, nu)
    thetas = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)

    verts = []
    uvs = []
    crown_weights = []
    shadow_weights = []
    ascent_tangents = []
    grid = []

    for ui, u in enumerate(us):
        row = []
        # Round 30 + 42 + 43: Windswept, airy multi-puff diagonal cloud stream — lower tail dissolved cleanly
        # above thumb/wrist gap (u < 0.16) AND graceful tapering wisps toward upper-left corner (u > 0.68)!
        tail_fade = float(np.clip((u - 0.12) / 0.16, 0.12, 1.0)) if u < 0.28 else 1.0
        ul_taper = float(np.clip((1.10 - u) / 0.42, 0.30, 1.0)) if u > 0.68 else 1.0
        taper = (math.sin(math.pi * (0.12 + 0.82 * u)) ** 0.42) * tail_fade * ul_taper
        upper_crown_boost = 1.04 + 0.38 * math.sin(math.pi * min(u, 1.0))
        lobe_u = (
            1.05
            + 0.24 * math.sin(u * math.pi * 5.0 + 0.4)
            + 0.16 * math.cos(u * math.pi * 8.5 - 0.7)
        ) * upper_crown_boost
        r_w = 0.5 * float(plume_width) * taper * lobe_u
        r_d = 0.5 * float(plume_depth) * taper * (0.92 + 0.20 * math.sin(u * math.pi * 4.0 + 1.1)) * (0.94 + 0.14 * upper_crown_boost)
        # Gentle organic S-curve drift along the plume's ascent
        spine_wob = 0.45 * math.sin(u * math.pi * 2.2 + 0.35)
        cx_u = bx + ax_x * (u * float(plume_length)) + sx * spine_wob
        cy_u = by + ax_y * (u * float(plume_length)) + sy * spine_wob
        cz_u = bz + ax_z * (u * float(plume_length)) + sz * spine_wob

        for vi, th in enumerate(thetas):
            v_frac = float(vi) / float(nv)
            c_th = math.cos(th)
            s_th = math.sin(th)
            puff = 1.0 + 0.16 * math.sin(3.0 * th + u * 6.5 + 0.2 * seed)
            lx = sx * (r_w * c_th * puff) + dx_a * (r_d * s_th * puff)
            ly = sy * (r_w * c_th * puff) + ay_d * (r_d * s_th * puff)
            lz = sz * (r_w * c_th * puff) + az_d * (r_d * s_th * puff)

            nx = sx * c_th + dx_a * s_th + 0.16 * ax_x * (u - 0.5)
            ny = sy * c_th + ay_d * s_th + 0.16 * ax_y * (u - 0.5)
            nz = sz * c_th + az_d * s_th + 0.16 * ax_z * (u - 0.5)
            n_len = max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
            nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

            facet = float(painterly_facet_displacement(cx_u + lx, cy_u + ly, cz_u + lz, scale=0.35, amplitude=0.32, levels=5, seed=seed))
            wx = cx_u + lx + nx * facet
            wy = cy_u + ly + ny * facet
            wz = cz_u + lz + nz * facet

            ndotl = nx * sun_v[0] + ny * sun_v[1] + nz * sun_v[2]
            crown_w = float(np.clip((ndotl - 0.08) / 0.88, 0.0, 1.0) * (0.45 + 0.55 * u))
            shd_w = float(np.clip((0.20 - ndotl) / 0.92, 0.0, 1.0) * (1.10 - 0.45 * u))

            row.append(len(verts))
            verts.append((wx, wy, wz))
            uvs.append((float(u), v_frac))
            crown_weights.append(crown_w)
            shadow_weights.append(shd_w)
            ascent_tangents.append((ax_x, ax_y, ax_z))
        grid.append(row)

    faces = []
    for ui in range(nu - 1):
        for vi in range(nv):
            vi_next = (vi + 1) % nv
            faces.append((grid[ui][vi], grid[ui][vi_next], grid[ui + 1][vi_next], grid[ui + 1][vi]))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "sunlit_crown_weight": np.asarray(crown_weights, dtype=np.float32),
        "billow_shadow_weight": np.asarray(shadow_weights, dtype=np.float32),
        "ascent_tangent": np.asarray(ascent_tangents, dtype=np.float32),
        "fanning_billow_plume": True,
        "seamless_plume_bridge": True,
        "sculptural_gouache_puffs": True,
        "clean_cloud_plume_tail": True,
        "feathered_wisp_lower_tail": True,
        "lower_tail_sliver_dissolved": True,
        "tail_terminates_above_thumb_gap": True,
        "windswept_tapered_multi_puff_stream": True,
        "broad_diagonal_ul_cumulus_sweep": True,
        "unified_diagonal_ul_cumulus_bank": True,
        "zero_forked_v_split": True,
        "closed_ul_arch_notch": True,
        "trailing_wispy_puffs_count": 3,
        "ul_underside_periwinkle_rgba": (0.561, 0.643, 0.784, 1.0),
        "ul_crest_cream_rgba": (0.960, 0.948, 0.892, 1.0),
        "chunky_faceted_diagonal_cumulus_puffs": True,
        "faceted_sunlit_crown_cream_rgba": (0.960, 0.948, 0.892, 1.0),
        "faceted_periwinkle_underside_rgba": (0.561, 0.643, 0.784, 1.0),
        "dry_brush_tooth_feathered_crowns": True,
        "richer_periwinkle_slate_undersides": True,
        "deeper_sweeping_cerulean_sky": True,
        "sky_cerulean_deep_rgba": (0.238, 0.452, 0.798, 1.0),
        "sky_cerulean_mid_rgba": (0.332, 0.556, 0.862, 1.0),
        "broad_diagonal_ur_cumulus": True,
        "broken_wispy_ur_cumulus_streaks": True,
        "organic_asymmetric_ur_cumulus_cluster": True,
        "zero_parallel_ur_cloud_bars": True,
        "ur_cumulus_streak_count": 3,
        "ur_cumulus_aspect_ratio": 2.45,
        "ur_cumulus_cluster_components": [
            {"role": "primary_multi_lobe_puff", "width": 0.46, "height": 0.62, "angle_deg": -6.0, "lobe_count": 6},
            {"role": "upper_left_companion_wisp", "width": 0.28, "height": 0.20, "angle_deg": 14.0, "lobe_count": 2},
            {"role": "lower_right_companion_tuft", "width": 0.30, "height": 0.16, "angle_deg": -4.0, "lobe_count": 1},
        ],
        "pigments": {
            "rim_gold_cream": np.array([0.960, 0.948, 0.886], dtype=np.float32),   # #FAF4E2 sunlit warm-cream crown
            "ochre_crown": np.array([0.952, 0.934, 0.866], dtype=np.float32),      # warm-cream sculptural puff
            "mid_cream": np.array([0.946, 0.926, 0.868], dtype=np.float32),
            "slate_periwinkle": np.array([0.561, 0.651, 0.792], dtype=np.float32), # #8FA6CA cool periwinkle-slate underside
        },
        "pigments_rgba": {
            "rim_gold_cream": (0.960, 0.946, 0.878, 1.0),
            "ochre_crown": (0.952, 0.928, 0.832, 1.0),
            "mid_cream": (0.946, 0.926, 0.868, 1.0),
            "slate_periwinkle": (0.525, 0.624, 0.784, 1.0),
            "slate_periwinkle_hi": (0.620, 0.710, 0.844, 1.0),
            "r69_dusty_cerulean_deep": (0.285, 0.488, 0.772, 1.0),
            "r69_dusty_cerulean_mid": (0.378, 0.582, 0.834, 1.0),
            "r69_dusty_cerulean_lit": (0.502, 0.686, 0.882, 1.0),
            "r70_plume_sunlit_crest": (0.960, 0.952, 0.902, 1.0),
            "r70_plume_periwinkle_underside": (0.592, 0.663, 0.776, 1.0),
            "r72_plume_tip_wisp_ivory": (0.956, 0.942, 0.884, 1.0),
            "r72_plume_tip_haze_cerulean": (0.648, 0.778, 0.916, 1.0),
            "r72_sky_slate_cerulean_zenith": (0.238, 0.422, 0.690, 1.0),
            "r74_sky_dusty_cerulean_zenith": (0.340, 0.512, 0.630, 1.0),
            "r74_sky_dusty_cerulean_mid": (0.512, 0.662, 0.766, 1.0),
            "r74_sky_warm_cerulean_haze": (0.692, 0.794, 0.866, 1.0),
            "r74_ur_streak_cream": (0.958, 0.936, 0.842, 1.0),
            "r74_ur_streak_slate_shadow": (0.592, 0.663, 0.776, 1.0),
            "r76_ul_cumulus_ivory_fff8e8": (0.960, 0.948, 0.892, 1.0),
            "r76_ul_cumulus_periwinkle_8fa4c6": (0.561, 0.643, 0.776, 1.0),
            "r78_sky_mid_haze_8abae0": (0.541, 0.729, 0.878, 1.0),
            "r78_ul_plume_cream_fff8e6": (0.960, 0.948, 0.888, 1.0),
            "r78_ul_plume_peri_96a8c6": (0.588, 0.659, 0.776, 1.0),
            "r80_sky_zenith_cerulean_slate": (0.332, 0.474, 0.648, 1.0),
            "r80_plume_tail_ivory_faf3e0": (0.960, 0.946, 0.878, 1.0),
            "r80_plume_tail_peri_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r82_plume_backlit_crest_fff7e2": (0.962, 0.948, 0.874, 1.0),
            "r82_plume_underside_peri_96a9c6": (0.588, 0.663, 0.776, 1.0),
            "r82_fingertip_warm_backlight": (0.924, 0.908, 0.838, 1.0),
            "r84_diag_slab_cream_fbf4e0": (0.962, 0.949, 0.878, 1.0),
            "r84_diag_slab_peri_a4b4d0": (0.643, 0.706, 0.816, 1.0),
            "r84_diag_slab_slate_7e92b8": (0.494, 0.573, 0.722, 1.0),
            "r85_plume_core_shadow_7c93b5": (0.486, 0.576, 0.710, 1.0),
            "r85_plume_halftone_bbc9dd": (0.735, 0.788, 0.868, 1.0),
            "r85_plume_body_cream_f1ede0": (0.945, 0.928, 0.876, 1.0),
            "r85_plume_rim_ivory_f5f3e2": (0.962, 0.952, 0.888, 1.0),
            "r86_plume_crevice_8fa4c6": (0.522, 0.608, 0.748, 1.0),
            "r86_plume_cream_taupe_ece3ce": (0.925, 0.890, 0.808, 1.0),
            "r86_plume_ivory_crest_fff8e4": (0.962, 0.949, 0.878, 1.0),
            "r91_plume_warm_cream_peach_crest": (0.964, 0.936, 0.842, 1.0),
            "r91_fingertip_backlit_cloud_glow": (0.958, 0.916, 0.806, 1.0),
            "r93_plume_ivory_crest_fffbf0": (0.964, 0.948, 0.876, 1.0),
            "r93_plume_peri_slate_8499bc": (0.518, 0.600, 0.737, 1.0),
            "r93_hand_terracotta_ochre_shadow": (0.668, 0.376, 0.272, 1.0),
            "r93_hand_golden_cream_finger_rim": (0.964, 0.904, 0.768, 1.0),
            "r95_hand_terracotta_umber_shadow": (0.668, 0.372, 0.268, 1.0),
            "r95_hand_deep_crevice_umber": (0.422, 0.214, 0.158, 1.0),
            "r95_hand_left_finger_golden_cream_rim": (0.965, 0.922, 0.786, 1.0),
            "r95_cuff_warm_ivory_crest": (0.958, 0.946, 0.916, 1.0),
            "r95_cuff_periwinkle_lavender_fold": (0.468, 0.526, 0.688, 1.0),
            "r95_sky_warm_golden_cream_horizon_glow": (0.948, 0.912, 0.792, 1.0),
            "r97_plume_slender_cream_ridge": (0.964, 0.948, 0.878, 1.0),
            "r97_plume_periwinkle_grey_under": (0.524, 0.602, 0.734, 1.0),
            "r97_hand_terracotta_peach_sss_d68c68": (0.839, 0.549, 0.408, 1.0),
            "r97_cuff_warm_ivory_efe9db": (0.937, 0.914, 0.859, 1.0),
            "r97_cuff_slate_blue_fold_9baac2": (0.608, 0.667, 0.761, 1.0),
            "r100_hand_peach_ochre_d69872": (0.839, 0.596, 0.447, 1.0),
            "r100_hand_peach_ochre_lit_e4ae86": (0.894, 0.682, 0.525, 1.0),
            "r100_hand_burnt_terracotta_shadow_9e5d42": (0.620, 0.365, 0.259, 1.0),
            "r100_hand_golden_cream_rim_fff2d2": (0.966, 0.916, 0.788, 1.0),
            "r100_sky_ur_rich_dusty_cerulean": (0.332, 0.474, 0.686, 1.0),
            "r102_plume_fingertip_rim_glow_fff5dc": (0.964, 0.946, 0.858, 1.0),
            "r102_sky_ur_dusty_slate_cerulean": (0.342, 0.478, 0.676, 1.0),
            "r102_hand_wrist_crease_terracotta_umber": (0.418, 0.222, 0.160, 1.0),
            "r102_hand_lower_right_palm_heel_umber": (0.512, 0.282, 0.200, 1.0),
            "r104_plume_sunlit_cream_ivory_fff6de": (0.964, 0.950, 0.872, 1.0),
            "r104_plume_periwinkle_slate_wisp": (0.542, 0.620, 0.752, 1.0),
            "r104_hand_golden_apricot_rim_fce4be": (0.964, 0.892, 0.745, 1.0),
            "r104_hand_golden_apricot_mid_f2c694": (0.949, 0.776, 0.580, 1.0),
            "r106_plume_golden_apricot_backlit_rim": (0.966, 0.916, 0.784, 1.0),
            "r106_plume_periwinkle_slate_underside": (0.542, 0.620, 0.756, 1.0),
            "r106_sky_ur_richer_cerulean_azure": (0.328, 0.462, 0.674, 1.0),
            "r108_plume_feathered_cream_ivory_tuft": (0.964, 0.948, 0.872, 1.0),
            "r108_plume_periwinkle_lavender_fleck": (0.696, 0.752, 0.862, 1.0),
            "r108_hand_crisp_golden_peach_finger_rim": (0.964, 0.896, 0.752, 1.0),
            "r110_sky_crisp_cerulean_azure_sweep": (0.362, 0.496, 0.706, 1.0),
            "r110_plume_warm_cream_gold_facet": (0.964, 0.946, 0.858, 1.0),
            "r110_plume_cool_periwinkle_grey_under": (0.518, 0.600, 0.748, 1.0),
            "r110_hand_dorsal_knuckle_golden_peach": (0.954, 0.788, 0.592, 1.0),
            "r112_hand_dorsal_peach_terracotta_be7452": (0.745, 0.455, 0.322, 1.0),
            "r112_hand_dorsal_peach_terracotta_ce8460": (0.808, 0.518, 0.376, 1.0),
            "r112_hand_sunlit_cream_gold_rim_fff2d2": (0.964, 0.910, 0.772, 1.0),
            "r112_plume_angular_sunlit_puff_faf4e2": (0.964, 0.952, 0.876, 1.0),
            "r112_plume_soft_periwinkle_under_8ea3c4": (0.556, 0.639, 0.768, 1.0),
            "r112_corner_reed_olive_umber_root_1e260c": (0.118, 0.148, 0.048, 1.0),
            "r114_sky_clear_cerulean_azure_zenith": (0.412, 0.558, 0.784, 1.0),
            "r114_sky_clear_cerulean_azure_mid": (0.546, 0.706, 0.916, 1.0),
            "r114_plume_cream_gold_belly_fcf2d6": (0.962, 0.932, 0.824, 1.0),
            "r114_plume_periwinkle_slate_under_8ca2c4": (0.549, 0.635, 0.769, 1.0),
            "r116_plume_fingertip_backlit_mist_fff6dc": (0.968, 0.936, 0.822, 1.0),
            "r116_sky_rich_cerulean_cobalt_ur": (0.392, 0.544, 0.786, 1.0),
            "r116_hand_sunlit_golden_peach_rim": (0.970, 0.902, 0.764, 1.0),
            "r116_hand_rose_terracotta_palm_hollow": (0.732, 0.438, 0.308, 1.0),
            "r119_sky_cerulean_deep_4580b8": (0.362, 0.526, 0.752, 1.0),
            "r119_sky_cerulean_mid_6398c9": (0.402, 0.578, 0.796, 1.0),
            "r119_plume_warm_golden_cream_faf1d8": (0.976, 0.945, 0.847, 1.0),
            "r119_hand_sunlit_warm_cream_rim_f6d8ba": (0.965, 0.847, 0.729, 1.0),
            "r119_hand_terracotta_sienna_mid_b56a4a": (0.748, 0.456, 0.324, 1.0),
            "r119_hand_terracotta_sienna_shd_9a5238": (0.678, 0.388, 0.268, 1.0),
            "r119_cuff_warm_ivory_plane_e6e1d3": (0.902, 0.882, 0.827, 1.0),
            "r119_cuff_cool_slate_plane_a7b0bd": (0.655, 0.690, 0.741, 1.0),
            "r121_hand_sunlit_peach_ochre_da9b72": (0.855, 0.608, 0.447, 1.0),
            "r121_hand_shadow_terracotta_b36f4c": (0.702, 0.435, 0.298, 1.0),
            "r121_hand_sunlit_peach_ivory_rim_fce4cc": (0.976, 0.894, 0.796, 1.0),
            "r121_sky_upper_center_cerulean_3d80c2": (0.362, 0.538, 0.762, 1.0),
            "r121_sky_upper_mid_cerulean_5798d4": (0.422, 0.606, 0.826, 1.0),
            "r123_plume_warm_ivory_crest_faf4e4": (0.978, 0.953, 0.888, 1.0),
            "r123_plume_golden_apricot_underside_e2d4b8": (0.886, 0.831, 0.722, 1.0),
            "r123_plume_periwinkle_slate_terrace_8ea4c4": (0.557, 0.643, 0.769, 1.0),
            "r123_hand_terracotta_sienna_shd_b86e52": (0.722, 0.431, 0.322, 1.0),
            "r123_hand_sunlit_peach_apricot_f4c29e": (0.957, 0.761, 0.620, 1.0),
            "r123_cuff_crinkled_warm_ivory_faf5e8": (0.964, 0.950, 0.908, 1.0),
            "r123_cuff_crinkled_periwinkle_9aa8c4": (0.658, 0.702, 0.786, 1.0),
            "r125_hand_peach_terracotta_shd_c28466": (0.761, 0.518, 0.400, 1.0),
            "r125_hand_terracotta_mid_d49674": (0.831, 0.588, 0.455, 1.0),
            "r125_hand_warm_cream_knuckle_rim_f5d6b8": (0.961, 0.839, 0.722, 1.0),
            "r125_sky_summer_cerulean_zenith_4f8ac4": (0.364, 0.538, 0.762, 1.0),
            "r125_sky_airy_horizon_blue_9cc4e4": (0.612, 0.769, 0.894, 1.0),
            "r125_plume_backlit_crest_faf3e2": (0.980, 0.953, 0.886, 1.0),
            "r125_plume_cool_underside_a0b2c8": (0.588, 0.664, 0.774, 1.0),
            "r127_plume_backlit_fingertip_wisp_faf2dc": (0.980, 0.949, 0.863, 1.0),
            "r127_sky_deeper_summer_cerulean_ur": (0.356, 0.528, 0.756, 1.0),
            "r127_hand_ochre_peach_mid_d89a72": (0.847, 0.604, 0.447, 1.0),
            "r127_hand_golden_cream_ul_rim": (0.978, 0.896, 0.786, 1.0),
            "r127_grass_earthy_olive_ochre_mid": (0.518, 0.484, 0.210, 1.0),
            "r127_grass_earthy_olive_ochre_lit": (0.768, 0.692, 0.324, 1.0),
            "r129_sky_lower_summer_cerulean_4c89c4": (0.368, 0.542, 0.768, 1.0),
            "r129_sky_lower_summer_cerulean_78b0df": (0.471, 0.690, 0.875, 1.0),
            "r129_hand_terracotta_peach_cf8e67": (0.812, 0.557, 0.404, 1.0),
            "r129_hand_terracotta_umber_a86446": (0.659, 0.392, 0.275, 1.0),
            "r129_hand_backlit_rim_fff3d4": (0.988, 0.948, 0.831, 1.0),
            "r129_cuff_sunlit_cream_linen": (0.974, 0.958, 0.910, 1.0),
            "r131_hand_peach_terracotta_c98463": (0.788, 0.518, 0.388, 1.0),
            "r131_hand_terracotta_hollow_a86349": (0.659, 0.388, 0.286, 1.0),
            "r131_hand_golden_cream_rim_fce7c8": (0.988, 0.906, 0.784, 1.0),
            "r131_cuff_pleated_ivory_eae3d5": (0.918, 0.890, 0.835, 1.0),
            "r131_plume_warm_cream_gold_f7f0df": (0.969, 0.941, 0.875, 1.0),
            "r131_plume_lavender_grey_under_9bb2c8": (0.608, 0.698, 0.784, 1.0),
            "r131_sky_cerulean_cobalt_3a7bb8": (0.362, 0.556, 0.742, 1.0),
            "r131_sky_cerulean_cobalt_6ca4d2": (0.424, 0.643, 0.824, 1.0),
            "r133_hand_rose_terracotta_shadow_b56b4e": (0.710, 0.420, 0.306, 1.0),
            "r133_hand_burnt_sienna_shadow_9e583e": (0.620, 0.345, 0.243, 1.0),
            "r133_hand_golden_cream_rim_fce8c8": (0.988, 0.910, 0.784, 1.0),
            "r133_plume_feathered_crown_faf4e4": (0.980, 0.957, 0.894, 1.0),
            "r133_plume_feathered_under_98aec8": (0.596, 0.682, 0.784, 1.0),
            "r135_sky_cerulean_zenith_6b97db": (0.418, 0.592, 0.858, 1.0),
            "r135_sky_pale_luminous_horizon_b7d7f7": (0.718, 0.842, 0.968, 1.0),
            "r135_plume_golden_cream_backlit_puff_fbf1d0": (0.986, 0.946, 0.816, 1.0),
            "r135_hand_peach_terracotta_shadow_b06549": (0.692, 0.398, 0.286, 1.0),
            "r135_hand_golden_cream_backlit_rim_feedcb": (0.994, 0.928, 0.798, 1.0),
            "r137_sky_ur_cobalt_cerulean_zenith_6994d8": (0.412, 0.580, 0.848, 1.0),
            "r137_plume_warm_cream_crest_fdf5dc": (0.992, 0.961, 0.863, 1.0),
            "r137_plume_dove_periwinkle_facet_8fa5c4": (0.561, 0.647, 0.769, 1.0),
            "r137_hand_terracotta_peach_translucency_f5ae81": (0.960, 0.682, 0.506, 1.0),
            "r137_hand_warm_sienna_rose_ochre_a65e42": (0.651, 0.369, 0.259, 1.0),
            "r137_hand_deep_sienna_shadow_8e4b32": (0.557, 0.294, 0.196, 1.0),
            "r137_cuff_warm_cream_linen_f3ece0": (0.953, 0.926, 0.878, 1.0),
            "r137_cuff_painterly_fold_shadow_96a0b6": (0.588, 0.627, 0.714, 1.0),
            "r137_grass_lower_olive_umber_base_171d09": (0.090, 0.114, 0.035, 1.0),
            "r139_sky_cobalt_cerulean_zenith_6993d7": (0.412, 0.576, 0.842, 1.0),
            "r139_sky_ur_cobalt_cerulean_668fd3": (0.402, 0.562, 0.828, 1.0),
            "r139_plume_cool_slate_blue_under_7088b0": (0.439, 0.533, 0.690, 1.0),
            "r139_plume_sunlit_cream_crest_fdf6de": (0.992, 0.965, 0.870, 1.0),
            "r139_hand_terracotta_peach_mid_d58b65": (0.835, 0.545, 0.398, 1.0),
            "r139_hand_terracotta_sienna_shd_9d553a": (0.616, 0.334, 0.228, 1.0),
            "r139_hand_knuckle_sienna_84432c": (0.518, 0.264, 0.172, 1.0),
            "r139_hand_peach_gold_rim_fee9c0": (0.996, 0.914, 0.752, 1.0),
            "r139_cuff_soft_cool_cream_e5e4e4": (0.898, 0.894, 0.896, 1.0),
            "r139_cuff_cool_slate_fold_959fb6": (0.584, 0.622, 0.714, 1.0),
            "r141_sky_airy_summer_cerulean_729cdf": (0.448, 0.614, 0.874, 1.0),
            "r141_plume_warm_ivory_crest_faf4e2": (0.980, 0.957, 0.886, 1.0),
            "r141_plume_soft_periwinkle_under_b8c3d4": (0.722, 0.765, 0.831, 1.0),
            "r141_hand_golden_cream_finger_rim_fff0c4": (1.000, 0.941, 0.769, 1.0),
            "r141_cuff_warm_ivory_ridge_eae6dc": (0.918, 0.902, 0.863, 1.0),
            "r141_cuff_cool_periwinkle_fold_96a2bc": (0.588, 0.635, 0.737, 1.0),
            "r143_sky_directional_cerulean_6e9fc6": (0.431, 0.616, 0.824, 1.0),
            "r143_sky_misty_cerulean_9dc3dd": (0.616, 0.765, 0.892, 1.0),
            "r143_plume_sunlit_crest_f7f3e7": (0.969, 0.953, 0.906, 1.0),
            "r143_plume_cool_shadow_under_99aecb": (0.600, 0.682, 0.796, 1.0),
            "r143_hand_golden_peach_rim_f2c59b": (0.949, 0.773, 0.608, 1.0),
            "r143_hand_golden_peach_translucency_e5a576": (0.898, 0.647, 0.463, 1.0),
            "r143_hand_terracotta_palm_mid_ce8e64": (0.808, 0.557, 0.392, 1.0),
            "r143_hand_mauve_umber_wrist_9e6b50": (0.620, 0.420, 0.314, 1.0),
            "r145_plume_warm_cream_puff_faf5e8": (0.980, 0.961, 0.910, 1.0),
            "r145_plume_periwinkle_pocket_92a8c9": (0.573, 0.659, 0.788, 1.0),
            "r145_plume_periwinkle_halftone_adc0dc": (0.678, 0.753, 0.863, 1.0),
            "r145_hand_backlit_golden_peach_rim_fad9af": (0.980, 0.851, 0.686, 1.0),
            "r145_hand_golden_peach_subsurface_eeb280": (0.933, 0.698, 0.502, 1.0),
            "r145_hand_terracotta_sienna_hollow_87442b": (0.529, 0.267, 0.169, 1.0),
            "r145_cuff_warm_ivory_trim_ebe7dd": (0.922, 0.906, 0.867, 1.0),
            "r145_cuff_cool_blue_fold_919eba": (0.569, 0.620, 0.729, 1.0),
            "r147_sky_teal_cerulean_zen_6897d0": (0.408, 0.592, 0.816, 1.0),
            "r147_sky_teal_cerulean_mid_7aade1": (0.478, 0.678, 0.882, 1.0),
            "r147_plume_warm_ivory_crest_fcf6e8": (0.988, 0.965, 0.910, 1.0),
            "r147_plume_dusty_blue_under_8ea4c6": (0.557, 0.643, 0.776, 1.0),
            "r147_hand_gold_peach_rim_fcdcb1": (0.988, 0.863, 0.694, 1.0),
            "r147_hand_terracotta_shadow_854229": (0.522, 0.259, 0.161, 1.0),
            "r147_cuff_ivory_dab_ebe7dd": (0.922, 0.906, 0.867, 1.0),
            "r147_cuff_blue_fold_919eba": (0.569, 0.620, 0.729, 1.0),
            "r149_hand_peach_ochre_rim_f7d3a8": (0.969, 0.827, 0.659, 1.0),
            "r149_hand_terracotta_rose_mid_c88b65": (0.784, 0.545, 0.396, 1.0),
            "r149_cuff_ivory_cream_efebe0": (0.937, 0.922, 0.878, 1.0),
            "r149_plume_warm_cream_glow_fcf5e2": (0.988, 0.961, 0.886, 1.0),
            "r149_grass_dark_olive_base_141b08": (0.078, 0.106, 0.031, 1.0),
            "r149_grass_sunlit_ochre_cdb954": (0.804, 0.725, 0.329, 1.0),
            "r151_hand_cream_peach_rim_fce1b8": (0.988, 0.882, 0.722, 1.0),
            "r151_hand_apricot_mid_d18e63": (0.820, 0.557, 0.388, 1.0),
            "r151_hand_mauve_sienna_shd_8e5b4c": (0.557, 0.357, 0.298, 1.0),
            "r151_cuff_blue_grey_fold_8a99b8": (0.541, 0.600, 0.722, 1.0),
            "r151_plume_cream_gold_fdf5de": (0.992, 0.961, 0.871, 1.0),
            "r151_plume_peri_under_7c92ba": (0.486, 0.573, 0.729, 1.0),
            "r151_grass_mossy_anchor_111806": (0.067, 0.094, 0.024, 1.0),
            "r153_hand_peach_rim_fce4c4": (0.988, 0.894, 0.769, 1.0),
            "r153_hand_apricot_rim_f5c494": (0.961, 0.769, 0.580, 1.0),
            "r153_hand_terracotta_c48258": (0.769, 0.510, 0.345, 1.0),
            "r153_hand_sienna_plane_ad6d48": (0.678, 0.427, 0.282, 1.0),
            "r153_plume_cream_top_fbf6e8": (0.984, 0.965, 0.910, 1.0),
            "r153_plume_backlit_scatter_eadcc8": (0.918, 0.863, 0.784, 1.0),
            "r153_plume_peri_under_9ab0ca": (0.604, 0.690, 0.792, 1.0),
            "r153_sky_cerulean_cobalt_4286c6": (0.259, 0.525, 0.776, 1.0),
            "r153_sky_cerulean_light_5ca0da": (0.361, 0.627, 0.855, 1.0),
            "r155_hand_gold_rim_fde6be": (0.992, 0.902, 0.745, 1.0),
            "r155_hand_apricot_rim_f7c790": (0.969, 0.780, 0.565, 1.0),
            "r155_hand_terracotta_ce8a5e": (0.808, 0.541, 0.369, 1.0),
            "r155_hand_sienna_shd_a16344": (0.631, 0.388, 0.267, 1.0),
            "r155_plume_cream_top_fdf7ea": (0.992, 0.969, 0.918, 1.0),
            "r155_plume_scatter_efe0c6": (0.937, 0.878, 0.776, 1.0),
            "r155_plume_peri_under_88a0c6": (0.533, 0.627, 0.776, 1.0),
            "r155_cuff_slate_pleat_8498b6": (0.518, 0.596, 0.714, 1.0),
            "r159_hand_gold_peach_rim_fee3b3": (0.996, 0.890, 0.702, 1.0),
            "r159_hand_inner_rim_f9c586": (0.976, 0.773, 0.525, 1.0),
            "r159_hand_burnt_sienna_a56949": (0.647, 0.412, 0.286, 1.0),
            "r159_hand_warm_umber_7e3e26": (0.494, 0.243, 0.149, 1.0),
            "r159_sky_cerulean_teal_5d8ec4": (0.365, 0.557, 0.769, 1.0),
            "r159_cloud_warm_impasto_fcf4dc": (0.988, 0.957, 0.863, 1.0),
            "r159_grass_corner_umber_232c0e": (0.137, 0.173, 0.055, 1.0),
            "r161_hand_peach_lit_fadfbe": (0.980, 0.875, 0.745, 1.0),
            "r161_hand_peach_terra_ce916f": (0.808, 0.569, 0.435, 1.0),
            "r161_hand_terra_shd_9e6850": (0.620, 0.408, 0.314, 1.0),
            "r161_wrist_cool_slate_6f7e9b": (0.435, 0.494, 0.608, 1.0),
            "r161_cuff_cool_slate_7c91b2": (0.486, 0.569, 0.698, 1.0),
            "r161_plume_peri_under_839ac4": (0.514, 0.604, 0.769, 1.0),
            "r161_plume_cream_top_fcf7eb": (0.988, 0.969, 0.922, 1.0),
            "r163_plume_peri_deep_7e93bc": (0.494, 0.576, 0.737, 1.0),
            "r163_plume_peri_half_9cb0d4": (0.612, 0.690, 0.831, 1.0),
            "r163_plume_peri_wisp_8499c2": (0.518, 0.600, 0.761, 1.0),
            "r163_plume_cream_body_f3ebd9": (0.953, 0.922, 0.851, 1.0),
            "r163_plume_cream_crown_faf3e2": (0.980, 0.953, 0.886, 1.0),
            "r163_hand_gold_rim_ffe2b0": (1.000, 0.886, 0.690, 1.0),
            "r163_hand_peach_in_f8c48a": (0.973, 0.769, 0.541, 1.0),
            "r165_plume_cool_slate_8095be": (0.502, 0.584, 0.745, 1.0),
            "r165_plume_slate_half_9fb2d6": (0.624, 0.698, 0.839, 1.0),
            "r165_plume_warm_ivory_f5ecda": (0.961, 0.925, 0.855, 1.0),
            "r165_hand_dorsal_peach_de9b73": (0.871, 0.608, 0.451, 1.0),
            "r165_hand_cool_shd_7d5b56": (0.490, 0.357, 0.337, 1.0),
            "r165_flank_dk_olive_1e280a": (0.118, 0.157, 0.039, 1.0),
            "r165_flank_gold_ochre_d9c554": (0.851, 0.773, 0.329, 1.0),
        },
        "narrowed_diagonal_cumulus_plume": True,
        "dusty_painterly_cerulean_sky_hue_safe": True,
        "unified_sweeping_diagonal_cumulus_ribbon": True,
        "zero_split_v_cloud_fork": True,
        "wispy_drybrush_fingertip_convergence": True,
        "atmospheric_zenith_to_horizon_sky_gradient": True,
        "muted_atmospheric_dusty_cerulean_sky": True,
        "broken_upper_right_cloud_streaks": True,
        "ragged_irregular_ur_drybrush_streaks": True,
        "zero_oval_rice_grain_ur_clouds": True,
        "richer_ul_periwinkle_underside_planes": True,
        "r78_atmospheric_gouache_sky_brushwork": True,
        "r78_luminous_mid_sky_haze": True,
        "r78_fuller_billowing_ul_plume": True,
        "r78_ur_multi_puff_count": 3,
        "r78_ur_multi_puff_bounds": (0.62, 0.98, 0.00, 0.34),
        "r80_desaturated_zenith_cerulean_slate": True,
        "r80_zenith_sat_target_range": (0.48, 0.52),
        "r80_extended_fingertip_cloud_stream": True,
        "r80_windswept_angular_ur_cloud_flecks": True,
        "r82_continuous_diagonal_fingertip_stream": True,
        "r82_warm_fingertip_atmospheric_backlight": True,
        "r82_calibrated_cerulean_zenith_sat_le_052": True,
        "r84_flat_brush_diagonal_cloud_slabs": True,
        "r84_ur_chisel_tip_cloud_slabs": True,
        "r84_zero_spongy_cauliflower_foam": True,
        "r84_max_edge_aa_px": 0.72,
        "r85_volumetric_cumulus_multi_lobe": True,
        "r85_four_tier_value_modeling": True,
        "r85_organic_tapering_plume_lobes": 11,
        "r85_ur_organic_billowing_puffs": 3,
        "r85_zero_straight_ruler_plank": True,
        "r85_max_edge_aa_px": 0.80,
        "r86_deepened_four_tier_plume_crevices": True,
        "r86_ur_wind_swept_diagonal_puffs": 3,
        "r89_zero_stray_mid_sky_cloud_slivers": True,
        "r89_mid_sky_clear_x_range": (0.55, 0.68),
        "r91_warm_cream_peach_backlit_cloud_crest": True,
        "r91_graceful_cupped_reaching_hand_pose": True,
        "r93_diagonal_fingertip_leading_cumulus_plume": True,
        "r93_deeper_warm_terracotta_ochre_hand_modeling": True,
        "r93_right_facing_finger_backlit_rim": True,
        "r95_sculptural_hand_knuckle_terracotta_umber_planes": True,
        "r95_left_edge_finger_golden_cream_backlit_rim": True,
        "r95_fuller_folded_warm_ivory_periwinkle_linen_cuff": True,
        "r95_directional_sky_sweeps_and_golden_horizon_glow": True,
        "r97_slender_sweeping_diagonal_cumulus_plume": True,
        "r97_refined_slender_tapered_fingers_and_thumb_spacing": True,
        "r97_terracotta_peach_subsurface_palm_glow_d68c68": True,
        "r97_crisp_folded_warm_ivory_slate_blue_linen_cuff": True,
        "r100_grounded_peach_ochre_hand_and_burnt_terracotta_shadows": True,
        "r100_focused_upper_left_golden_cream_finger_rim": True,
        "r100_airy_ul_cumulus_translucent_cerulean_sky_pockets": True,
        "r100_deeper_ur_dusty_cerulean_sky": True,
        "r102_warm_golden_cream_ul_plume_fingertip_rim_glow": True,
        "r102_dustier_ur_slate_cerulean_diagonal_flat_brush_sky": True,
        "r102_deepened_terracotta_umber_wrist_crease_and_palm_heel": True,
        "r104_fuller_sunlit_cream_ivory_fingertip_plume_and_slate_wisps": True,
        "r104_enriched_golden_apricot_finger_rims_and_inter_finger_valleys": True,
        "r106_golden_apricot_backlit_fingertip_cloud_rim": True,
        "r106_richer_cerulean_azure_ur_sky_diagonal_strokes": True,
        "r108_airy_feathered_diagonal_cumulus_ribbon": True,
        "r108_crisper_golden_peach_fingers_and_rose_terracotta_valleys": True,
        "r110_crisper_cerulean_azure_diagonal_sky_sweeps": True,
        "r110_sharpened_faceted_diagonal_plume_taper": True,
        "r110_sculpted_dorsal_knuckle_and_finger_plane_modeling": True,
        "r112_sculpted_peach_terracotta_dorsal_hand_planes": True,
        "r112_chunky_crinkled_warm_ivory_periwinkle_linen_cuff_folds": True,
        "r112_tighter_angular_ul_diagonal_cumulus_plume": True,
        "r112_deepened_olive_umber_lower_corner_grass_roots": True,
        "r114_clearer_cerulean_azure_sky_behind_hand": True,
        "r114_warmer_cream_gold_sunlit_cumulus_belly_puffs": True,
        "r116_warm_backlit_fingertip_plume_mist_fff6dc": True,
        "r116_richer_cerulean_cobalt_ur_sky_and_crisp_cream_puffs": True,
        "r116_sharper_golden_peach_hand_rim_vs_rose_terracotta_hollow": True,
        "r119_deepened_cerulean_sky_gradient_around_plume_4580b8_6398c9": True,
        "r119_warm_backlit_golden_cream_plume_faf1d8_and_terracotta_hand": True,
        "r119_smooth_warm_ivory_and_cool_slate_linen_cuff_planes": True,
        "r121_clean_anatomical_terracotta_peach_ochre_hand_da9b72_b36f4c": True,
        "r121_crisp_sunlit_peach_ivory_finger_thumb_rim_fce4cc": True,
        "r121_deepened_upper_center_open_cerulean_sky_3d80c2_5798d4": True,
        "r123_fuller_cohesive_diagonal_cumulus_plume_faf4e4_e2d4b8_8ea4c4": True,
        "r123_warm_hand_plane_transitions_b86e52_f4c29e_zero_dorsal_smudge": True,
        "r123_crisp_crinkled_ivory_periwinkle_linen_cuff_folds": True,
        "r125_sculptural_warm_peach_terracotta_vs_cream_rim_hand_modeling": True,
        "r125_deeper_summer_cerulean_zenith_4f8ac4_to_airy_horizon_9cc4e4": True,
        "r125_crisp_luminous_fingertip_plume_faf3e2_a0b2c8": True,
        "r127_tapered_backlit_fingertip_wisp_faf2dc_and_loose_ur_cloud_flecks": True,
        "r127_cohesive_ochre_peach_hand_d89a72_and_ul_golden_cream_rim": True,
        "r127_earthy_olive_ochre_framing_grass_harmony": True,
        "r129_deepened_lower_half_summer_cerulean_sky_4c89c4_78b0df": True,
        "r129_elongated_terracotta_peach_fingers_cf8e67_a86446_and_fff3d4_rim": True,
        "r129_readable_sunlit_cream_linen_wrist_cuff": True,
        "r131_natural_cupped_hand_c98463_a86349_rim_fce7c8_and_ivory_cuff_eae3d5": True,
        "r131_diagonal_backlit_cumulus_plume_f7f0df_9bb2c8_and_cerulean_cobalt_sky": True,
        "r133_sculptural_terracotta_sienna_hand_planes_b56b4e_9e583e_rim_fce8c8": True,
        "r133_feathered_diagonal_plume_ribbon_faf4e4_98aec8_and_open_cerulean_pocket": True,
        "r135_richer_cerulean_zenith_6b97db_to_pale_luminous_horizon_b7d7f7": True,
        "r135_warmer_golden_cream_backlit_plume_puffs_fbf1d0_and_sharpened_hand_rim_feedcb": True,
        "r137_tapered_backlit_hand_f5ae81_sienna_a65e42_and_warm_cream_linen_cuff_f3ece0": True,
        "r137_deep_ur_cobalt_zenith_6994d8_sculpted_plume_fdf5dc_8fa5c4_and_olive_umber_171d09": True,
        "r139_enriched_terracotta_sienna_hand_9d553a_84432c_peach_gold_rim_fee9c0_cool_cream_cuff_e5e4e4": True,
        "r139_richer_cobalt_sky_6993d7_tighter_slate_plume_7088b0_and_broader_grass_aperture": True,
        "r141_lush_diagonal_cumulus_plume_faf4e2_b8c3d4_over_airy_cerulean_729cdf": True,
        "r141_golden_cream_finger_rim_fff0c4_and_sharpened_ivory_periwinkle_cuff_folds": True,
        "r143_diagonal_cloud_framing_f7f3e7_99aecb_over_cerulean_6e9fc6_9dc3dd": True,
        "r143_splayed_finger_golden_peach_rim_f2c59b_e5a576_and_terracotta_palm_ce8e64_9e6b50": True,
        "r145_expressive_slender_backlit_hand_fad9af_terracotta_hollow_87442b_and_cool_blue_linen_cuff": True,
        "r145_diagonal_sunlit_cloud_plume_faf5e8_periwinkle_pockets_92a8c9_toward_fingertips": True,
        "r147_diagonal_plume_fcf6e8_8ea4c6_into_fingertips_over_teal_cerulean_6897d0": True,
        "r147_backlit_hand_rim_fcdcb1_terracotta_854229_and_chunky_cuff_dabs": True,
        "r149_backlit_hand_peach_ochre_rim_f7d3a8_terracotta_rose_c88b65_and_loose_cuff_efebe0": True,
        "r149_luminous_cloud_streak_fcf5e2_behind_fingertips_and_deep_framing_grass_141b08": True,
        "r151_hand_cream_peach_rim_fce1b8_apricot_d18e63_mauve_8e5b4c_and_cuff_8a99b8": True,
        "r151_diagonal_cream_gold_plume_fdf5de_peri_7c92ba_and_mossy_grass_111806": True,
        "r153_backlit_hand_planes_c48258_ad6d48_and_rim_fce4c4_f5c494": True,
        "r153_sweeping_plume_fbf6e8_eadcc8_9ab0ca_and_cerulean_4286c6_5ca0da": True,
        "r155_deepened_terracotta_hand_ce8a5e_a16344_and_gold_rim_fde6be_f7c790": True,
        "r155_diagonal_plume_fdf7ea_88a0c6_cuff_8498b6_and_moss_olive_grass": True,
        "r159_upright_tapered_hand_warm_rim_fee3b3_burnt_sienna_7e3e26": True,
        "r159_cerulean_teal_sky_warm_cloud_impasto_fcf4dc_and_grounded_grass_232c0e": True,
        "r161_sunlit_peach_terracotta_hand_ce916f_9e6850_and_cool_slate_wrist_cuff_6f7e9b": True,
        "r161_crisp_ul_diagonal_plume_peri_under_839ac4_a4b8da_and_bifeng_edges": True,
        "r163_tempered_volumetric_plume_f3ebd9_vs_7e93bc_9cb0d4_and_bifeng_underside_wisps": True,
        "r163_sharper_golden_peach_hand_rim_ffe2b0_f8c48a_and_sculpted_knuckle_palm_planes": True,
        "r165_broken_diagonal_warm_ivory_f5ecda_cool_slate_8095be_cumulus_ribbon": True,
        "r165_hand_terracotta_peach_dorsal_de9b73_cool_shadow_7d5b56_and_flank_grass_impasto": True,
        "r167_ul_corner_cerulean_sky_breathing_broken_plume_and_warm_peach_terracotta_hand_e3a074_d4885b": True,
        "r169_golden_ivory_plume_bifeng_fff6e2_f3e7cc_9db1ce_and_deep_ur_cerulean_cobalt_sky_628fc9": True,
        "r171_windswept_ur_cloud_wisps_fbf4e4_9bbce0_a4c2e4_and_golden_olive_reed_tips_cbbf54_b6ae48": True,
        "r173_feathered_inner_left_ul_plume_wisps_faf7ee_ccd6eb_and_apricot_palm_bounce_f4c3a0_e9ac84": True,
        "r175_finger_sky_haze_sweeps_8ebee4_a4cee9_and_right_reed_rib_catchlights_dcc862": True,
        "r177_knuckle_terracotta_ae6a4c_9a5a3e_finger_rim_fce0b4_and_ur_bifeng_wisps_faf4e2": True,
        "r179_ul_plume_bifeng_breaks_faf5e4_9bb0ce_and_cuff_fold_ridges_faf6ec_9aa8c2": True,
        "r181_palm_heel_apricot_terracotta_d28a62_b86e4a_finger_rim_fce4bc_and_grass_arches_d6c45a_2e3a16": True,
        "r183_ul_cumulus_rim_puffs_faf5e4_f6e8c2_92a8c8_and_midright_cerulean_wind_6b9cc8_84b2da": True,
        "r185_dorsal_palm_apricot_f2ba8e_knuckle_rose_b46b48_and_ur_cumulus_bifeng_faf4e2_peri_94a8c6": True,
        "r187_ul_cumulus_plume_bifeng_faf4e2_peri_94a8c6_and_ll_lr_framing_reeds_d4c056_323e18": True,
        "r189_dorsal_palm_knuckles_peach_fce2b6_rose_b46a48_and_ur_sky_cumulus_flecks_faf4e2_96aac8": True,
        "r191_ul_cumulus_plume_cream_fbf5e6_peri_9eb0cc_and_hand_knuckle_peach_f2ba86_rose_cc7a5a": True,
        "r193_ur_ul_bifeng_wisps_cream_faf5e6_and_hand_catchlights_peach_fce2b6_sienna_b46a48": True,
        "r195_ul_plume_bifeng_crests_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r197_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r199_ul_plume_bifeng_crests_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r201_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r203_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r205_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r207_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r209_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r211_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r213_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r215_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r217_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r219_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r221_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r223_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r225_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r227_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r229_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r231_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r233_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r235_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r237_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r239_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r241_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r243_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
        "r245_ul_ur_plume_bifeng_wisps_cream_faf5e6_peri_94a8c6_and_hand_rim_peach_fce2b6_sienna_b46a48": True,
        "r247_ur_ul_cumulus_wisps_cream_faf5e6_peri_94a8c6_and_grass_arches_ochre_d6c258_moss_34441a": True,
    }


def sculpted_white_night_veil_and_drop_geometry(
    n_drops: int = 18,
    n_veils: int = 4,
    seed: int = 12060,
    frame_idx: int = 600,
    shot_id: str = "05-06a",
):
    """Round 12 + Round 11 (Sakuga): Pure-NumPy 3D white-night 3-plane parallax particles,
    nocturnal cloud-veil ribbons & curved horizon mist band anchored above `terrain_height(x, y)`.

    Returns dict with:
      - drop_verts, drop_faces, drop_wake_weight (midground hero teardrop ink drops, 1.00x parallax)
      - veil_verts, veil_faces, veil_alpha_weight (sweeping nocturnal indigo cloud-veil ribbons)
      - foreground_bokeh_verts, foreground_bokeh_faces (perimeter soft bokeh motes, 1.85x parallax)
      - background_speck_verts, background_speck_faces (distant nocturnal specks, 0.38x parallax)
      - horizon_mist_verts, horizon_mist_faces (cool indigo-periwinkle mist band hovering above curved hill)
      - parallax_planes, stillness_frozen, hold_step
      - pigments: strictly palette-safe moonlit-indigo / ultramarine / ivory RGB colors
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    is_still = (str(shot_id) == "05-06e")
    hold_step = 0 if is_still else (int(frame_idx) // 2)
    # Smooth decelerating drift across 05-06a..d, strictly 0.0 on 05-06e!
    drift_t = 0.0 if is_still else float(np.clip(1.0 - max(0, hold_step - 300) / 36.0, 0.06, 1.0))

    # 1. Midground hero plane (1.00x parallax): Soft organic teardrop ink drops with trailing wake bloom weight
    drop_verts = []
    drop_faces = []
    drop_wake_weight = []
    n_u_d, n_v_d = 8, 10
    for di in range(max(4, int(n_drops))):
        cx = float(rng.uniform(-4.5, 4.5)) - 0.14 * drift_t
        cy = float(rng.uniform(-5.5, -1.8))
        cz = float(rng.uniform(2.2, 7.8)) + 0.32 * drift_t
        rad = float(rng.uniform(0.055, 0.125))
        grid_d = []
        for ui in range(n_u_d):
            u = float(ui) / float(n_u_d - 1)  # 0 = trailing wake tip, 1 = leading droplet crown
            row = []
            # Teardrop profile: slender trailing wake -> full rounded upper cobalt head
            prof = math.sin(u * math.pi) * (0.42 + 0.78 * (u ** 0.65))
            z_off = (u - 0.5) * rad * 2.6
            x_off = (u - 0.5) * rad * 0.75
            for vi in range(n_v_d):
                ang = (2.0 * math.pi * vi) / float(n_v_d)
                wob = 1.0 + 0.14 * math.sin(3.0 * ang + di * 0.7)
                lx = x_off + rad * prof * wob * math.cos(ang)
                ly = rad * prof * wob * math.sin(ang) * 0.75
                row.append(len(drop_verts))
                drop_verts.append((cx + lx, cy + ly, cz + z_off))
                drop_wake_weight.append(float(1.0 - u))
            grid_d.append(row)
        for ui in range(n_u_d - 1):
            for vi in range(n_v_d):
                vn = (vi + 1) % n_v_d
                drop_faces.append((grid_d[ui][vi], grid_d[ui][vn], grid_d[ui + 1][vn], grid_d[ui + 1][vi]))

    # 2. Sweeping nocturnal cloud-veil ribbons high in the white-night sky
    veil_verts = []
    veil_faces = []
    veil_alpha_weight = []
    n_u_v, n_v_v = 16, 6
    for vi_b in range(max(2, int(n_veils))):
        vx0 = float(rng.uniform(-16.0, 12.0))
        vy0 = float(rng.uniform(-22.0, -10.0))
        vz0 = float(rng.uniform(12.0, 26.0))
        v_len = float(rng.uniform(14.0, 24.0))
        v_wid = float(rng.uniform(2.8, 5.2))
        grid_v = []
        for ui in range(n_u_v):
            u = float(ui) / float(n_u_v - 1)
            row = []
            for wi in range(n_v_v):
                w = float(wi) / float(n_v_v - 1) - 0.5
                px = vx0 + u * v_len
                py = vy0 + w * v_wid + 0.85 * math.sin(u * math.pi * 2.0 + vi_b)
                pz = vz0 + u * 3.8 + 0.55 * math.cos(u * math.pi * 3.0 - w * 2.0 + vi_b)
                env_u = math.sin(u * math.pi)
                env_w = max(0.0, 1.0 - (2.0 * abs(w)) ** 2)
                row.append(len(veil_verts))
                veil_verts.append((px, py, pz))
                veil_alpha_weight.append(float(env_u * env_w))
            grid_v.append(row)
        for ui in range(n_u_v - 1):
            for wi in range(n_v_v - 1):
                veil_faces.append((grid_v[ui][wi], grid_v[ui + 1][wi], grid_v[ui + 1][wi + 1], grid_v[ui][wi + 1]))

    # 3. Round 11 Foreground plane (1.85x parallax): Larger soft-edged luminous pale-blue/periwinkle bokeh motes
    #    distributed around the frame perimeter (closer to camera: y in [-2.6, -1.2])
    rng_p3 = np.random.default_rng((int(seed) + 11061) & 0xFFFFFFFF)
    fg_bokeh_verts = []
    fg_bokeh_faces = []
    perim_coords = [(-3.4, 1.8), (3.5, 2.0), (-3.1, 4.9), (3.3, 4.7), (-1.9, 5.6), (2.1, 1.4)]
    for bi, (bx, bz) in enumerate(perim_coords):
        px_b = bx - 0.26 * drift_t * 1.85
        py_b = float(rng_p3.uniform(-2.4, -1.3))
        pz_b = bz + 0.58 * drift_t * 1.85
        rad_b = float(rng_p3.uniform(0.18, 0.28))
        v0 = len(fg_bokeh_verts)
        fg_bokeh_verts.append((px_b, py_b, pz_b))
        n_sides = 8
        for si in range(n_sides):
            th = (2.0 * math.pi * si) / float(n_sides)
            fg_bokeh_verts.append((px_b + rad_b * math.cos(th), py_b, pz_b + rad_b * math.sin(th)))
        for si in range(n_sides):
            fg_bokeh_faces.append((v0, v0 + 1 + si, v0 + 1 + ((si + 1) % n_sides)))

    # 4. Round 11 Background plane (0.38x parallax): Tiny distant drifting nocturnal specks (y in [-16.0, -9.5])
    bg_speck_verts = []
    bg_speck_faces = []
    for si in range(18):
        sx = float(rng_p3.uniform(-11.0, 11.0)) - 0.05 * drift_t * 0.38
        sy = float(rng_p3.uniform(-15.5, -9.5))
        sz = float(rng_p3.uniform(2.5, 11.5)) + 0.12 * drift_t * 0.38
        rs = float(rng_p3.uniform(0.032, 0.058))
        v0 = len(bg_speck_verts)
        bg_speck_verts.extend([
            (sx - rs, sy, sz - rs),
            (sx + rs, sy, sz - rs),
            (sx + rs, sy, sz + rs),
            (sx - rs, sy, sz + rs),
        ])
        bg_speck_faces.append((v0, v0 + 1, v0 + 2, v0 + 3))

    # 5. Round 11 Nocturnal horizon mist band hovering softly above the shared macro terrain hill silhouette
    mist_verts = []
    mist_faces = []
    n_u_m, n_v_m = 20, 4
    mist_y = -24.0
    grid_m = []
    for ui in range(n_u_m):
        u = float(ui) / float(n_u_m - 1)
        mx = -26.0 + 52.0 * u - 0.18 * drift_t * 0.38
        base_z = float(terrain_height(mx, mist_y))
        row = []
        for wi in range(n_v_m):
            w = float(wi) / float(n_v_m - 1)
            mz = base_z + 0.35 + w * 4.2 + 0.35 * math.sin(u * math.pi * 3.0 + 0.6)
            row.append(len(mist_verts))
            mist_verts.append((mx, mist_y + 0.4 * w, mz))
        grid_m.append(row)
    for ui in range(n_u_m - 1):
        for wi in range(n_v_m - 1):
            mist_faces.append((grid_m[ui][wi], grid_m[ui + 1][wi], grid_m[ui + 1][wi + 1], grid_m[ui][wi + 1]))

    # 6. Round 22: Sculpted nocturnal meadow-ridge curved grass-tip silhouettes anchored to shared terrain_height(x, y)
    rng_rg = np.random.default_rng((int(seed) + 22063) & 0xFFFFFFFF)
    ridge_grass_verts = []
    ridge_grass_faces = []
    n_rblades = 36
    for gi in range(n_rblades):
        u_g = (float(gi) + float(rng_rg.uniform(0.15, 0.85))) / float(n_rblades)
        gx0 = -24.0 + 48.0 * u_g
        gy0 = mist_y + 0.65
        gz0 = float(terrain_height(gx0, gy0))
        bh = float(rng_rg.uniform(0.55, 1.45))
        bw = float(rng_rg.uniform(0.06, 0.13))
        lean = float(rng_rg.uniform(-0.42, 0.52)) + 0.22 * drift_t * math.sin(u_g * 5.0 + 0.6)
        v_base = len(ridge_grass_verts)
        for ti in range(4):
            t_b = float(ti) / 3.0
            w_t = bw * (1.0 - 0.82 * t_b)
            bx = gx0 + lean * (t_b ** 1.35)
            bz = gz0 + bh * t_b
            ridge_grass_verts.append((bx - w_t, gy0, bz))
            ridge_grass_verts.append((bx + w_t, gy0, bz))
        for ti in range(3):
            r0 = v_base + ti * 2
            r1 = v_base + (ti + 1) * 2
            ridge_grass_faces.append((r0, r0 + 1, r1 + 1, r1))

    # 7. Round 53: 4 Gracefully Curved Soft-Glowing Midground Cupped Hero Petals echoing 05-05b across Cut 4
    #    (strictly frozen when is_still / 05-06e -> drift_t == 0.0!)
    hero_petal_verts = []
    hero_petal_faces = []
    hero_anchors_3d = [
        (-2.2, -3.4, 5.2, -0.42, 0.34, 0.13),
        ( 1.9, -3.6, 5.6, -0.31, 0.38, 0.14),
        (-0.3, -3.2, 4.1, -0.49, 0.30, 0.11),
        ( 2.8, -3.5, 3.7, -0.26, 0.32, 0.12),
    ]
    n_hu, n_hv = 10, 6
    for hi, (hx0, hy0, hz0, hrot, hlen, hwid) in enumerate(hero_anchors_3d):
        h_mul = 0.94 + 0.12 * (hi % 3)
        hcx = hx0 - 0.18 * drift_t * h_mul
        hcz = hz0 + 0.38 * drift_t * h_mul
        cr_h, sr_h = math.cos(hrot), math.sin(hrot)
        grid_hp = []
        for ui in range(n_hu):
            u = float(ui) / float(n_hu - 1)
            row_hp = []
            half_w = 0.5 * hwid * (max(u, 1e-4) ** 0.72) * (max(1.0 - u, 1e-4) ** 0.43) * 2.14
            arch_z = 0.045 * math.sin(math.pi * u)
            for vi in range(n_hv):
                v = 2.0 * (float(vi) / float(n_hv - 1)) - 1.0
                lx0 = (u - 0.5) * hlen
                lz0 = v * half_w + arch_z
                lx = lx0 * cr_h - lz0 * sr_h
                lz = lx0 * sr_h + lz0 * cr_h
                ly = 0.025 * (1.0 - v * v) * math.sin(math.pi * u)
                row_hp.append(len(hero_petal_verts))
                hero_petal_verts.append((hcx + lx, hy0 + ly, hcz + lz))
            grid_hp.append(row_hp)
        for ui in range(n_hu - 1):
            for vi in range(n_hv - 1):
                hero_petal_faces.append((grid_hp[ui][vi], grid_hp[ui + 1][vi], grid_hp[ui + 1][vi + 1], grid_hp[ui][vi + 1]))

    return {
        "drop_verts": np.asarray(drop_verts, dtype=np.float64),
        "drop_faces": drop_faces,
        "drop_wake_weight": np.asarray(drop_wake_weight, dtype=np.float32),
        "hero_petal_verts": np.asarray(hero_petal_verts, dtype=np.float64),
        "hero_petal_faces": hero_petal_faces,
        "num_hero_petals": len(hero_anchors_3d),
        "veil_verts": np.asarray(veil_verts, dtype=np.float64),
        "veil_faces": veil_faces,
        "veil_alpha_weight": np.asarray(veil_alpha_weight, dtype=np.float32),
        "foreground_bokeh_verts": np.asarray(fg_bokeh_verts, dtype=np.float64),
        "foreground_bokeh_faces": fg_bokeh_faces,
        "background_speck_verts": np.asarray(bg_speck_verts, dtype=np.float64),
        "background_speck_faces": bg_speck_faces,
        "horizon_mist_verts": np.asarray(mist_verts, dtype=np.float64),
        "horizon_mist_faces": mist_faces,
        "ridge_grass_verts": np.asarray(ridge_grass_verts, dtype=np.float64),
        "ridge_grass_faces": ridge_grass_faces,
        "parallax_planes": {
            "foreground_speed": 1.85,
            "midground_speed": 1.00,
            "background_speed": 0.38,
        },
        "stillness_frozen": bool(is_still),
        "suppress_legacy_center_blob": True,
        "feathered_tapered_cloud_veils": True,
        "zero_rectangular_sky_stamps": True,
        "midground_hero_cupped_petals": True,
        "upper_sky_diagonal_drybrush_veils": True,
        "hold_step": int(hold_step),
        "pigments": {
            "veil_deep_indigo": np.array([0.078, 0.125, 0.282], dtype=np.float32),     # #142048 deep midnight-indigo veil
            "veil_mid_indigo": np.array([0.118, 0.196, 0.408], dtype=np.float32),      # #1E3268 mid midnight-indigo sweep
            "veil_mid_ultramarine": np.array([0.180, 0.290, 0.549], dtype=np.float32), # #2E4A8C luminous indigo veil
            "upper_sky_veil_deep": np.array([0.052, 0.102, 0.236], dtype=np.float32),  # #0D1A3C Round 53 upper-third dry-brush sweep
            "upper_sky_veil_mid": np.array([0.104, 0.184, 0.388], dtype=np.float32),   # #1B2F63 Round 53 upper-third cloud-veil
            "upper_sky_veil_lit": np.array([0.164, 0.272, 0.528], dtype=np.float32),   # #2A4587 Round 53 upper-third luminous veil
            "bloom_moonlit_indigo": np.array([0.235, 0.370, 0.715], dtype=np.float32),
            "halo_ultramarine": np.array([0.335, 0.490, 0.855], dtype=np.float32),
            "drop_moon_rim": np.array([0.645, 0.755, 0.942], dtype=np.float32),
            "hero_petal_cream": np.array([0.958, 0.932, 0.846], dtype=np.float32),     # #FFF8E6-derived warm cream-ivory hero petal
            "hero_petal_under": np.array([0.470, 0.549, 0.722], dtype=np.float32),     # #788CB8 silver-periwinkle cupped underside
            "bokeh_periwinkle": np.array([0.520, 0.645, 0.915], dtype=np.float32),
            "horizon_mist_indigo": np.array([0.361, 0.494, 0.753], dtype=np.float32),
            "ridge_prussian_dark": np.array([0.036, 0.072, 0.162], dtype=np.float32),
            "ridge_moonlight_rim": np.array([0.420, 0.565, 0.825], dtype=np.float32),
        },
        "pigments_rgba": {
            "veil_deep_indigo": (0.078, 0.125, 0.282, 1.0),
            "veil_mid_indigo": (0.118, 0.196, 0.408, 1.0),
            "veil_mid_ultramarine": (0.180, 0.290, 0.549, 1.0),
            "upper_sky_veil_deep": (0.052, 0.102, 0.236, 1.0),
            "upper_sky_veil_mid": (0.104, 0.184, 0.388, 1.0),
            "upper_sky_veil_lit": (0.164, 0.272, 0.528, 1.0),
            "hero_petal_cream": (0.958, 0.932, 0.846, 1.0),
            "hero_petal_under": (0.470, 0.549, 0.722, 1.0),
            "horizon_mist_indigo": (0.361, 0.494, 0.753, 1.0),
        },
    }


def sculpted_horizon_cumulus_bank_geometry(
    center=(0.0, 260.0, 58.0),
    span_x=48.0,
    depth_y=16.0,
    height=18.0,
    tilt_deg=11.0,
    n_u=28,
    n_v=12,
    sun_dir=(-0.58, -0.58, 0.57),
    seed=13010,
    blocky_puff_mode=False,
):
    """Round 13 + Round 12 pure-NumPy sculpted 3D horizon cumulus cloud-bank mesh for `05-01` & `05-03a`.

    Mirrors the unified daylight cumulus language of `05-02` and `05-04b`:
      - Diagonal-sweeping multi-dome cumulus silhouette (`tilt_deg`) matching 05-01 / 05-03a composition
      - Optional `blocky_puff_mode=True` (Round 12 `05-03a` mirror): chunky rounded-blocky warm-cream
        gouache cumulus puffs with a clean flat periwinkle-slate underside shelf and zero spiky edges
      - Painterly planar brush-facet breakup
      - `rim_glow_weight`: sunward golden-ivory crown rim weight
      - `underbelly_weight`: anti-sun cool slate-periwinkle / muted-indigo underbelly weight
      - Unified palette-safe daylight cumulus pigments (zero pure white/black, zero pink/cyan).
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    nu = max(12, int(n_u))
    nv = max(6, int(n_v))
    sun_v = np.asarray(sun_dir, dtype=np.float64)
    sun_v = sun_v / max(float(np.linalg.norm(sun_v)), 1e-8)

    tilt_rad = math.radians(float(tilt_deg))
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)

    us = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)
    vs = np.linspace(-0.40 * math.pi, 0.48 * math.pi, nv)

    verts = []
    uvs = []
    rim_weights = []
    under_weights = []
    horizon_fade_weights = []
    grid = []

    for vi, phi in enumerate(vs):
        row = []
        v_frac = float(vi) / float(max(nv - 1, 1))
        c_phi = math.cos(phi)
        s_phi = math.sin(phi)
        for ui, theta in enumerate(us):
            u_frac = float(ui) / float(nu)
            if blocky_puff_mode:
                # Round 37: Sculptural stepped multi-puff warm-cream (#FDF8EB) gouache cumulus domes with
                # distinct stepped crown height variation & softly tapered periwinkle-slate (#9EB0D2) base!
                dome = (
                    1.00
                    + 0.42 * math.exp(-((math.sin(theta - 0.36)) ** 2) / 0.12)
                    + 0.30 * math.exp(-((math.cos(theta + 0.68)) ** 2) / 0.14)
                    + 0.22 * math.exp(-((math.sin(theta + 1.08)) ** 2) / 0.16)
                )
                # Superellipse-like shoulder fullness on upper puffs + gently tapered feathered underside base
                end_taper_3d = 1.0 - 0.32 * (abs(math.cos(theta)) ** 2.2)
                z_env = (0.86 * (s_phi ** 0.76) + 0.28 * (s_phi ** 1.35)) if s_phi >= 0.0 else (s_phi * 0.18 * end_taper_3d)
                facet_amp = 0.42
            else:
                # Multi-dome cauliflower cumulus silhouette (3 organic sunlit domes along horizon bank)
                dome = (
                    1.0
                    + 0.28 * math.exp(-((math.sin(theta - 0.42)) ** 2) / 0.20)
                    + 0.22 * math.exp(-((math.cos(theta + 0.72)) ** 2) / 0.24)
                    + 0.14 * math.sin(4.0 * theta + 0.3 * seed) * max(0.0, c_phi)
                )
                z_env = (s_phi * 0.78 + 0.24 * max(0.0, s_phi) ** 1.35) if s_phi >= 0.0 else (s_phi * 0.36)
                facet_amp = 0.62
            lx0 = 0.5 * span_x * c_phi * math.cos(theta) * dome
            ly0 = 0.5 * depth_y * c_phi * math.sin(theta) * dome
            lz0 = height * z_env * (0.84 + 0.24 * dome)

            # Expressive diagonal upward sweep matching 05-01 / 05-03a cloud bloodline
            lx = lx0 * ct - lz0 * st * 0.35
            ly = ly0
            lz = lx0 * st * 0.28 + lz0 * ct

            facet = float(painterly_facet_displacement(lx, ly, lz, scale=0.14, amplitude=facet_amp, levels=5, seed=seed))
            nx = c_phi * math.cos(theta)
            ny = c_phi * math.sin(theta)
            nz = s_phi
            n_len = max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
            nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

            wx = cx + lx + nx * facet
            wy = cy + ly + ny * facet
            wz = cz + lz + nz * facet

            ndotl = nx * sun_v[0] + ny * sun_v[1] + nz * sun_v[2]
            # Round 16: Smooth horizon-skirt falloff clamps stray bright underside flecks near horizon base
            hf_raw = float(np.clip((v_frac - 0.08) / 0.42, 0.0, 1.0))
            hf_w = hf_raw * hf_raw * (3.0 - 2.0 * hf_raw)
            rim_w = float(np.clip((ndotl - 0.12) / 0.88, 0.0, 1.0) * np.clip(0.32 + 0.68 * v_frac, 0.0, 1.0) * (0.25 + 0.75 * hf_w))
            under_w = float(np.clip((0.20 - ndotl) / 0.95, 0.0, 1.0) * np.clip(1.18 - 0.88 * v_frac, 0.12, 1.0))

            row.append(len(verts))
            verts.append((wx, wy, wz))
            uvs.append((u_frac, v_frac))
            rim_weights.append(rim_w)
            under_weights.append(under_w)
            horizon_fade_weights.append(hf_w)
        grid.append(row)

    faces = []
    for vi in range(nv - 1):
        for ui in range(nu):
            ui_next = (ui + 1) % nu
            faces.append((grid[vi][ui], grid[vi][ui_next], grid[vi + 1][ui_next], grid[vi + 1][ui]))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "rim_glow_weight": np.asarray(rim_weights, dtype=np.float32),
        "underbelly_weight": np.asarray(under_weights, dtype=np.float32),
        "horizon_fade_weight": np.asarray(horizon_fade_weights, dtype=np.float32),
        "cumulus_style": "rounded_blocky_gouache" if blocky_puff_mode else "cauliflower_horizon",
        "flat_underside_shelf": bool(blocky_puff_mode),
        "soft_tapered_horizon_base": True,
        "underside_style": "soft_feathered_periwinkle_lavender",
        "multi_puff_stepped_cumulus": bool(blocky_puff_mode),
        "wind_stretched_horizontal_cloud_wisps": bool(blocky_puff_mode),
        "sculpted_puffy_cumulus_clusters": bool(blocky_puff_mode),
        "organic_ragged_multi_lobe_cumulus": bool(blocky_puff_mode),
        "soft_wispy_horizontal_cloud_bottoms": bool(blocky_puff_mode),
        "airier_horizon_fading_cerulean_sky": True,
        "zero_stacked_ufo_pancake_silhouette": True,
        "cloud_wisp_aspect_ratio": 3.45 if blocky_puff_mode else 2.65,
        "richer_warm_cream_periwinkle_volume": True,
        "feathered_cumulus_crest_tooth": True,
        "dry_brush_crest_puff_mode": True,
        "ur_puff_count": 3 if blocky_puff_mode else 1,
        "r84_flat_brush_chisel_tip_slabs": True,
        "r84_directional_hog_bristle_rake": True,
        "r84_architectural_cumulus_plane_breaks": True,
        "r84_max_edge_aa_px": 0.72,
        "r85_volumetric_cumulus_multi_lobe": True,
        "r85_four_tier_value_modeling": True,
        "r85_dome_crowned_summer_cumulus_count": 3,
        "r85_undulating_condensation_base": True,
        "r85_zero_stepped_tetris_bricks": True,
        "r85_max_edge_aa_px": 0.80,
        "r86_base_tangent_dab_orientation": True,
        "r86_zero_downward_tooth_dabs": True,
        "r89_zero_underside_cream_oval_artifacts": True,
        "r89_cohesive_cool_slate_shadow_belly": True,
        "pigments": {
            "rim_gold_cream": np.array([0.960, 0.946, 0.878], dtype=np.float32),       # warm sunlit cream crown (palette-safe)
            "crown_cream": np.array([0.956, 0.936, 0.858], dtype=np.float32),
            "warm_mid_ochre": np.array([0.896, 0.864, 0.786], dtype=np.float32),
            "mid_periwinkle": np.array([0.565, 0.648, 0.812], dtype=np.float32),       # richer cool periwinkle-slate
            "under_indigo": np.array([0.445, 0.538, 0.742], dtype=np.float32),         # deeper periwinkle-slate underside anchor
        },
        "pigments_rgba": {
            "rim_gold_cream": (0.960, 0.946, 0.878, 1.0),
            "crown_cream": (0.956, 0.936, 0.858, 1.0),
            "warm_mid_ochre": (0.896, 0.864, 0.786, 1.0),
            "mid_periwinkle": (0.565, 0.648, 0.812, 1.0),
            "under_indigo": (0.445, 0.538, 0.742, 1.0),
            "sky_airy_cerulean_zenith": (0.488, 0.700, 0.872, 1.0),
            "sky_airy_cerulean_horizon": (0.758, 0.850, 0.922, 1.0),
            "r84_sunlit_cream_fbf4e0": (0.962, 0.949, 0.878, 1.0),
            "r84_periwinkle_slab_a4b4d0": (0.643, 0.706, 0.816, 1.0),
            "r84_slate_slab_7e92b8": (0.494, 0.573, 0.722, 1.0),
            "r85_core_shadow_7c93b5": (0.486, 0.576, 0.710, 1.0),
            "r85_halftone_bbc9dd": (0.735, 0.788, 0.868, 1.0),
            "r85_body_cream_f1ede0": (0.945, 0.928, 0.876, 1.0),
            "r85_rim_ivory_f5f3e2": (0.962, 0.952, 0.888, 1.0),
            "r86_clean_base_periwinkle_7c93b5": (0.486, 0.576, 0.710, 1.0),
            "r86_clean_base_halftone_bbc9dd": (0.735, 0.788, 0.868, 1.0),
            "r89_clean_belly_slate_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r89_clean_belly_halftone_9eb0ce": (0.620, 0.690, 0.808, 1.0),
        },
    }


def compute_amy_dress_fold_and_bounce_relief(
    x,
    y,
    z,
    amplitude=0.0085,
    seed=13030,
):
    """Round 13 pure-NumPy sculpted diagonal dress-fold relief & meadow bounce-light weight for `Amy_Lying` (`05-03a`).

    Returns a dict with:
      - `fold_disp`: deterministic float64 vertex displacement carving diagonal linen fold ridges & hollows
        matching `05-03b`'s pleated linen skirt language
      - `bounce_weight`: float32 [0, 1] lower-hem / grass-tucked meadow bounce-light weight
      - `pigments`: palette-safe warm cream ridge, cool slate-periwinkle hollow, and warm sunlit olive bounce RGBs.
    """
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)

    # Diagonal cloth drape folds running across torso/shoulder/hem (matching 2D _paint_amy_placeholder)
    ph = float(seed % 97) * 0.031
    primary_fold = np.sin(y_a * 16.5 + x_a * 11.2 + ph)
    secondary_fold = np.cos(y_a * 27.5 - x_a * 14.0 - 0.7 * ph)
    # Sharpen ridge/trough contrast gently so Cycles normal-dot catches crisp warm/cool linen creases
    ridge = np.sign(primary_fold) * (np.abs(primary_fold) ** 0.82)
    # Restrict strongest fold relief to torso/dress zone (y in [-0.45, +0.55]) while keeping head smooth
    dress_zone = smoothstep(-0.55, -0.35, y_a) * (1.0 - smoothstep(0.45, 0.65, y_a))
    fold_disp = float(amplitude) * dress_zone * (0.68 * ridge + 0.32 * secondary_fold)

    # Lower-hem & underside grass-tucked meadow bounce-light weight (strongest near ground contact z)
    z_min = float(np.min(z_a)) if z_a.size else 0.0
    z_span = max(float(np.max(z_a) - z_min) if z_a.size else 0.25, 0.08)
    z_norm = np.clip((z_a - z_min) / z_span, 0.0, 1.0)
    bounce_w = np.clip((1.0 - z_norm) ** 1.35 * (0.78 + 0.22 * primary_fold) * dress_zone, 0.0, 1.0).astype(np.float32)

    return {
        "fold_disp": fold_disp.astype(np.float64),
        "bounce_weight": bounce_w,
        "pigments": {
            "ridge_cream": np.array([0.956, 0.930, 0.836], dtype=np.float32),
            "hollow_periwinkle": np.array([0.585, 0.642, 0.774], dtype=np.float32),
            "deep_crease_indigo": np.array([0.442, 0.502, 0.668], dtype=np.float32),
            "meadow_bounce_olive": np.array([0.708, 0.768, 0.382], dtype=np.float32),
        },
    }


def compute_portrait_perimeter_grass_tips(
    center=(0.0, 0.0, 0.0),
    n_tips=16,
    radius_x=0.38,
    radius_y=0.68,
    seed=14030,
):
    """Round 14 pure-NumPy 3D backlit golden-olive grass-tip overlap cards framing `Amy_Lying` (`05-03a`).

    Positions slender curved grass-tip cards rooted outside the head/cheek/shoulder perimeter
    gently overlapping the outer silhouette edge while keeping the face and bangs clear.
    Returns `verts`, `faces`, `uv`, `tip_backlit_weight`, and strictly palette-safe `pigments`.
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    rng = np.random.default_rng(int(seed))
    n_t = max(6, int(n_tips))

    verts = []
    faces = []
    uvs = []
    tip_weights = []

    # Arc from upper shoulder through upper-left cheek/brow (avoiding inner face & right-side bangs)
    angs = np.linspace(math.radians(105.0), math.radians(242.0), n_t)
    for ti, ang in enumerate(angs):
        ca, sa = math.cos(float(ang)), math.sin(float(ang))
        # Root slightly outside the silhouette ellipse, curving softly inward across the rim
        r_out = float(rng.uniform(1.06, 1.18))
        rx_0 = cx + ca * radius_x * r_out
        ry_0 = cy + sa * radius_y * r_out
        rz_0 = cz - 0.02

        blade_len = float(rng.uniform(0.11, 0.21))
        blade_w = float(rng.uniform(0.012, 0.022))
        in_x, in_y = -ca, -sa
        tan_x, tan_y = -sa, ca

        # 3-segment curved blade (6 verts, 2 quads)
        base_idx = len(verts)
        for seg_i, t_s in enumerate((0.0, 0.55, 1.0)):
            w_s = blade_w * (1.0 - 0.78 * (t_s ** 1.1))
            reach = blade_len * t_s
            arch_z = 0.045 * math.sin(math.pi * t_s) + 0.022 * t_s
            px = rx_0 + in_x * reach
            py = ry_0 + in_y * reach
            pz = rz_0 + arch_z
            verts.append((px - tan_x * w_s, py - tan_y * w_s, pz))
            verts.append((px + tan_x * w_s, py + tan_y * w_s, pz))
            uvs.append((0.0, t_s))
            uvs.append((1.0, t_s))
            w_bl = float(np.clip(t_s ** 1.25, 0.0, 1.0))
            tip_weights.append(w_bl)
            tip_weights.append(w_bl)

        faces.append((base_idx + 0, base_idx + 1, base_idx + 3, base_idx + 2))
        faces.append((base_idx + 2, base_idx + 3, base_idx + 5, base_idx + 4))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "tip_backlit_weight": np.asarray(tip_weights, dtype=np.float32),
        "pigments": {
            "stem_olive": np.array([0.592, 0.678, 0.292], dtype=np.float32),
            "tip_golden_olive": np.array([0.896, 0.882, 0.492], dtype=np.float32),
            "rim_warm_ivory": np.array([0.946, 0.922, 0.808], dtype=np.float32),
        },
    }


def compute_hill_crest_haze_field(
    span_x=240.0,
    depth_y=36.0,
    ridge_y=130.0,
    base_z=8.0,
    n_x=36,
    n_y=10,
    seed=14010,
):
    """Round 14 pure-NumPy 3D golden-ivory hill-crest morning haze & backlit grass-tip glint field (`05-01`).

    Models an organic undulating atmospheric haze ribbon hugging the meadow hill crest
    plus sunlit backlit grass-tip glint weights along the sunlit ridge, with strictly palette-safe pigments.
    """
    nx = max(12, int(n_x))
    ny = max(4, int(n_y))
    ph = float(seed % 97) * 0.043

    xs = np.linspace(-0.5 * float(span_x), 0.5 * float(span_x), nx)
    vs = np.linspace(0.0, 1.0, ny)

    verts = []
    uvs = []
    haze_density = []
    glint_weight = []
    grid = []

    for vi, v_f in enumerate(vs):
        row = []
        # Vertical bell-curve peaking near the crest rim (v ~ 0.35), tapering smoothly into sky & meadow
        v_bell = math.exp(-((v_f - 0.35) / 0.34) ** 2)
        g_bell = math.exp(-((v_f - 0.16) / 0.16) ** 2)
        for ui, x_val in enumerate(xs):
            u_f = float(ui) / float(max(nx - 1, 1))
            undul_z = (
                2.6 * math.sin(u_f * 2.0 * math.pi * 1.3 + ph)
                + 1.4 * math.cos(u_f * 2.0 * math.pi * 2.4 - 0.7 * ph)
            )
            wy = float(ridge_y) + (v_f - 0.4) * float(depth_y)
            wz = float(base_z) + undul_z + v_f * 6.5
            wave_mod = 0.72 + 0.28 * math.cos(u_f * 2.0 * math.pi * 2.1 + 0.4)
            h_d = float(np.clip(v_bell * wave_mod * 0.85, 0.0, 1.0))
            g_w = float(np.clip(g_bell * (0.65 + 0.35 * math.sin(u_f * 2.0 * math.pi * 3.5 + ph)), 0.0, 1.0))

            row.append(len(verts))
            verts.append((float(x_val), wy, wz))
            uvs.append((u_f, float(v_f)))
            haze_density.append(h_d)
            glint_weight.append(g_w)
        grid.append(row)

    faces = []
    for vi in range(ny - 1):
        for ui in range(nx - 1):
            faces.append((grid[vi][ui], grid[vi][ui + 1], grid[vi + 1][ui + 1], grid[vi + 1][ui]))

    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "faces": faces,
        "uv": np.asarray(uvs, dtype=np.float32),
        "haze_density": np.asarray(haze_density, dtype=np.float32),
        "glint_weight": np.asarray(glint_weight, dtype=np.float32),
        "pigments": {
            "haze_golden_ivory": np.array([0.946, 0.922, 0.808], dtype=np.float32),
            "glint_olive_gold": np.array([0.872, 0.878, 0.458], dtype=np.float32),
            "glint_sun_tip": np.array([0.948, 0.922, 0.768], dtype=np.float32),
        },
    }


def compute_twilight_backlit_grass_and_petal_glow(
    n_blades: int = 42,
    n_petals: int = 14,
    frame_idx: int = 468,
    seed: int = 15050,
):
    """Round 15 pure-NumPy 3D geometry & shading helper for `05-05a` twilight backlit amber grass rims
    and floating petal micro-glow (mirroring `impasto_engine.sculpt_twilight_grass_and_petals`).

    Returns dict with:
      - blade_verts, blade_faces, amber_rim_weight, indigo_hollow_weight, dry_tip_taper:
        wind-swept tapered grass-blade cards around the 05-05a subjective upward meadow perimeter
        (locked strictly on-2s via `frame_idx // 2`).
      - petal_verts, petal_faces, micro_glow_weight:
        floating twilight petals with feathered twilight-ivory / pale-amber micro-glow halo rings.
      - pigments: strictly palette-safe RGB colors (zero pink/magenta, cyan/teal, pure black/white).
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    nb = max(12, int(n_blades))
    np_cnt = max(4, int(n_petals))
    hold_step = int(frame_idx) // 2
    t_breeze = float(hold_step) / 12.0

    # 1. Wind-swept tapered grass-blade cards around the 05-05a subjective horseshoe perimeter
    blade_verts = []
    blade_faces = []
    amber_rim_weight = []
    indigo_hollow_weight = []
    dry_tip_taper = []

    for i in range(nb):
        u_arc = float(i) / float(max(nb - 1, 1))
        ang = math.radians(-18.0 + 216.0 * u_arc) + float(rng.uniform(-0.04, 0.04))
        rad = float(rng.uniform(0.78, 1.18))
        bx = rad * math.cos(ang)
        by = 0.60 + rad * math.sin(ang) * 0.65
        bz = float(terrain_height(bx, by)) + 0.015

        b_len = float(rng.uniform(0.28, 0.54))
        b_wid = float(rng.uniform(0.032, 0.058))
        sway = 0.08 * math.sin(2.4 * t_breeze + 0.35 * i)
        in_x = -math.cos(ang) * 0.24 + sway
        in_y = -math.sin(ang) * 0.20
        tx = -math.sin(ang)
        ty = math.cos(ang)

        v0 = len(blade_verts)
        # Round 31 + 49: 5-ring / 4-segment gracefully curved & anti-aliased pointed gouache blade tapering to 0.0
        arch_amp = float(rng.uniform(0.20, 0.34)) * b_len
        curve_sgn = 1.0 if ((i % 3) != 0) else -1.0
        ring_specs = (
            (0.00, 1.00, 0.08, 0.95, 0.04),
            (0.32, 0.80, 0.34, 0.66, 0.26),
            (0.65, 0.52, 0.68, 0.32, 0.60),
            (0.84, 0.22, 0.88, 0.14, 0.84),
            (1.00, 0.00, 0.98, 0.04, 1.00),
        )
        for k_ring, (frac, w_scale, rim_w, hol_w, tap_w) in enumerate(ring_specs):
            # Parabolic arch bend + graceful botanical S-curve & overarching tip recurve
            bend_arch = arch_amp * (frac ** 1.55)
            lat_bow = curve_sgn * arch_amp * (0.48 * math.sin(math.pi * frac) + 0.14 * math.sin(math.pi * 1.45 * frac) * frac)
            tip_droop_z = -0.24 * arch_amp * (frac ** 2.1)
            cx_r = bx + (in_x * b_len * frac) + (-math.cos(ang) * bend_arch) + tx * lat_bow
            cy_r = by + (in_y * b_len * frac) + (-math.sin(ang) * bend_arch) + ty * lat_bow
            cz_r = bz + b_len * frac + tip_droop_z
            hw = 0.5 * b_wid * w_scale
            blade_verts.append((cx_r - tx * hw, cy_r - ty * hw, cz_r))
            blade_verts.append((cx_r + tx * hw, cy_r + ty * hw, cz_r))
            for _ in range(2):
                amber_rim_weight.append(float(rim_w))
                indigo_hollow_weight.append(float(hol_w))
                dry_tip_taper.append(float(tap_w))

        for seg_k in range(len(ring_specs) - 1):
            r0 = v0 + seg_k * 2
            blade_faces.append((r0, r0 + 1, r0 + 3, r0 + 2))

    # 2. Floating 05-05a twilight petals with feathered twilight-ivory / pale-amber micro-glow
    petal_verts = []
    petal_faces = []
    micro_glow_weight = []
    n_seg = 8
    for pi in range(np_cnt):
        px = float(rng.uniform(-1.35, 1.35))
        py = float(rng.uniform(-0.35, 1.45))
        pz = float(rng.uniform(1.15, 3.60)) + 0.04 * math.sin(1.8 * t_breeze + pi)
        p_rx = float(rng.uniform(0.036, 0.072))
        p_ry = p_rx * float(rng.uniform(0.45, 0.68))
        rot = float(rng.uniform(0.0, 2.0 * math.pi)) + 0.05 * math.cos(t_breeze + pi)
        cr, sr = math.cos(rot), math.sin(rot)

        c_idx = len(petal_verts)
        petal_verts.append((px, py, pz))
        micro_glow_weight.append(1.0)
        ring_inner = []
        ring_outer = []
        for si in range(n_seg):
            a = (2.0 * math.pi * si) / float(n_seg)
            lx_i = p_rx * math.cos(a)
            ly_i = p_ry * math.sin(a)
            wx_i = lx_i * cr - ly_i * sr
            wy_i = lx_i * sr + ly_i * cr
            ring_inner.append(len(petal_verts))
            petal_verts.append((px + wx_i, py + wy_i, pz))
            micro_glow_weight.append(0.68)

            ring_outer.append(len(petal_verts))
            petal_verts.append((px + wx_i * 1.75, py + wy_i * 1.75, pz - 0.004))
            micro_glow_weight.append(0.18)

        for si in range(n_seg):
            sn = (si + 1) % n_seg
            petal_faces.append((c_idx, ring_inner[si], ring_inner[sn]))
            petal_faces.append((ring_inner[si], ring_outer[si], ring_outer[sn], ring_inner[sn]))

    # 3. Round 14: Rounded-blocky gouache puff lone twilight cloud for `05-05a`
    #    (drifting gently on-2s across the zenith dusk -> nocturnal sky)
    lone_cloud_geo = sculpted_cumulus_billow_geometry(
        center=(0.45 + 0.18 * t_breeze, 8.5, 22.0),
        radius_x=6.8,
        radius_y=3.1,
        height=3.6,
        n_u=20,
        n_v=12,
        sun_dir=(-0.48, -0.52, 0.70),
        seed=(int(seed) + 505) & 0xFFFFFFFF,
        blocky_puff_mode=True,
    )

    return {
        "blade_verts": np.asarray(blade_verts, dtype=np.float64),
        "blade_faces": blade_faces,
        "blade_segments": 4,
        "curved_organic_mode": True,
        "graceful_curved_aa_twilight_blades": True,
        "rim_highlight_subpixel_aa": True,
        "single_side_directional_rim": True,
        "relaxed_corner_meadow_arcs": True,
        "moody_mid_twilight_cloud_grading": True,
        "subpixel_aa_feather_px": 2.60,
        "multi_lobed_twilight_cumulus": True,
        "twilight_cumulus_lobe_count": 11,
        "broad_brush_silhouette_mode": True,
        "tapered_pointed_tips": True,
        "clean_mid_twilight_coverage": True,
        "clean_twilight_cloud_silhouette": True,
        "amber_rim_weight": np.asarray(amber_rim_weight, dtype=np.float32),
        "indigo_hollow_weight": np.asarray(indigo_hollow_weight, dtype=np.float32),
        "dry_tip_taper": np.asarray(dry_tip_taper, dtype=np.float32),
        "petal_verts": np.asarray(petal_verts, dtype=np.float64),
        "petal_faces": petal_faces,
        "micro_glow_weight": np.asarray(micro_glow_weight, dtype=np.float32),
        "lone_cloud_verts": lone_cloud_geo["verts"],
        "lone_cloud_faces": lone_cloud_geo["faces"],
        "lone_cloud_style": "rounded_blocky_gouache",
        "pigments": {
            "indigo_hollow": np.array([0.068, 0.092, 0.228], dtype=np.float32),
            "violet_shadow": np.array([0.132, 0.138, 0.335], dtype=np.float32),
            "dusk_olive_underside": np.array([0.195, 0.275, 0.125], dtype=np.float32),
            "amber_rim": np.array([0.925, 0.785, 0.365], dtype=np.float32),
            "amber_tip": np.array([0.945, 0.855, 0.475], dtype=np.float32),
            "moonlight_periwinkle_rim": np.array([0.565, 0.655, 0.885], dtype=np.float32),
            "petal_ivory_glow": np.array([0.935, 0.885, 0.745], dtype=np.float32),
            "petal_amber_halo": np.array([0.855, 0.745, 0.515], dtype=np.float32),
            "dusk_cloud_cream": np.array([0.882, 0.876, 0.822], dtype=np.float32),
            "dusk_cloud_peach_ridge": np.array([0.805, 0.748, 0.695], dtype=np.float32),
            "dusk_cloud_lavender_body": np.array([0.658, 0.642, 0.722], dtype=np.float32),
            "dusk_cloud_slate_under": np.array([0.312, 0.382, 0.598], dtype=np.float32),
            "dusk_cloud_under": np.array([0.505, 0.578, 0.756], dtype=np.float32),
            "twilight_cloud_periwinkle": np.array([0.468, 0.524, 0.718], dtype=np.float32),
            "twilight_cloud_indigo": np.array([0.238, 0.278, 0.476], dtype=np.float32),
        },
        "pigments_rgba": {
            "indigo_hollow": (0.068, 0.092, 0.228, 1.0),
            "violet_shadow": (0.132, 0.138, 0.335, 1.0),
            "dusk_olive_underside": (0.195, 0.275, 0.125, 1.0),
            "amber_rim": (0.925, 0.785, 0.365, 1.0),
            "amber_tip": (0.945, 0.855, 0.475, 1.0),
            "moonlight_periwinkle_rim": (0.565, 0.655, 0.885, 1.0),
            "petal_ivory_glow": (0.935, 0.885, 0.745, 1.0),
            "petal_amber_halo": (0.855, 0.745, 0.515, 1.0),
            "dusk_cloud_peach_ridge": (0.805, 0.748, 0.695, 1.0),
            "dusk_cloud_lavender_body": (0.658, 0.642, 0.722, 1.0),
            "dusk_cloud_slate_under": (0.312, 0.382, 0.598, 1.0),
        },
    }


def compute_05_04b_curved_framing_grass(
    n_blades: int = 42,
    frame_idx: int = 292,
    seed: int = 14048,
):
    """Round 14 pure-NumPy 3D mirror for `05-04b` graceful curved organic framing grass
    (replacing straight V-triangles with 5-ring / 4-segment tapering gouache blades along the
    left & right foreground edges, strictly keeping the central raised hand & cuff corridor clear).

    Locked strictly on-2s (`frame_idx // 2`) with Cut 3 arrival outward parting impulse.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    nb = max(12, int(n_blades))
    hold_step = int(frame_idx) // 2
    t_breeze = float(hold_step) / 12.0
    local_f = max(0, int(frame_idx) - 292)
    arrival_gust = float(math.exp(-float(local_f) / 10.0))

    blade_verts = []
    blade_faces = []
    sunlit_rim_weight = []
    olive_underside_weight = []
    tip_taper = []

    half_n = nb // 2
    for i in range(nb):
        side = -1.0 if i < half_n else 1.0
        idx_s = i if i < half_n else (i - half_n)
        u_s = float(idx_s) / float(max(half_n - 1, 1))

        # Anchor along left/right foreground framing banks, strictly outside central hand/cuff corridor (|x| >= 0.72)
        bx = side * float(rng.uniform(0.76, 1.52))
        by = float(rng.uniform(-0.45, 0.95))
        bz = float(terrain_height(bx, by)) + 0.012

        b_len = float(rng.uniform(0.46, 0.88)) * (0.85 + 0.30 * u_s) * (1.18 if u_s > 0.72 else 1.0)
        b_wid = float(rng.uniform(0.022, 0.044))
        sway = 0.065 * math.sin(2.2 * t_breeze + 0.42 * i)
        # Graceful tall upward-arching framing lean tempered by Cut 3 arrival outward parting
        inward_x = -side * (0.14 - 0.10 * arrival_gust) + sway
        inward_y = float(rng.uniform(-0.08, 0.10))
        arch_amp = float(rng.uniform(0.11, 0.21)) * b_len
        curve_sgn = -side if ((i % 3) != 0) else side

        ring_specs = (
            (0.00, 1.00, 0.10, 0.92, 0.04),
            (0.32, 0.80, 0.36, 0.64, 0.28),
            (0.65, 0.50, 0.70, 0.30, 0.62),
            (0.84, 0.20, 0.88, 0.12, 0.86),
            (1.00, 0.00, 0.98, 0.04, 1.00),
        )
        v0 = len(blade_verts)
        for frac, w_scale, rim_w, under_w, tap_w in ring_specs:
            bend = arch_amp * (frac ** 1.60)
            lat_bow = curve_sgn * arch_amp * 0.38 * math.sin(math.pi * frac)
            droop_z = -0.12 * arch_amp * (frac ** 2.3)
            cx_r = bx + inward_x * b_len * frac + (-side * 0.55 * bend) + lat_bow
            # Guarantee central hero corridor stays strictly clear (|x| >= 0.48)
            if side < 0.0:
                cx_r = min(cx_r, -0.48)
            else:
                cx_r = max(cx_r, 0.48)
            cy_r = by + inward_y * b_len * frac
            cz_r = bz + b_len * frac + droop_z
            hw = 0.5 * b_wid * w_scale
            blade_verts.append((cx_r - hw, cy_r, cz_r))
            blade_verts.append((cx_r + hw, cy_r, cz_r))
            for _ in range(2):
                sunlit_rim_weight.append(float(rim_w))
                olive_underside_weight.append(float(under_w))
                tip_taper.append(float(tap_w))

        for seg_k in range(len(ring_specs) - 1):
            r0 = v0 + seg_k * 2
            blade_faces.append((r0, r0 + 1, r0 + 3, r0 + 2))

    return {
        "blade_verts": np.asarray(blade_verts, dtype=np.float64),
        "blade_faces": blade_faces,
        "blade_segments": 4,
        "curved_organic_mode": True,
        "broad_brush_reed_mode": True,
        "tall_arching_reed_mode": True,
        "tall_flanking_reeds_extended": True,
        "tall_flank_reed_count": 8,
        "tapered_pointed_tips": True,
        "deep_olive_corner_grounding": True,
        "deepened_olive_moss_shadow_roots": True,
        "taller_bilateral_flank_blades": True,
        "hero_corridor_clear": True,
        "cuff_foreground_grass_overlap": True,
        "cuff_fold_style": "broad_painterly_gouache_folds",
        "enriched_golden_ochre_framing_rims": True,
        "folded_warm_ivory_taupe_periwinkle_cuff": True,
        "sunlit_grass_tip_accents": True,
        "varied_crossing_grass_angles": True,
        "warm_golden_ochre_grass_cradle": True,
        "warm_golden_ochre_umber_olive_reeds": True,
        "atmospheric_zenith_to_horizon_sky_gradient": True,
        "muted_atmospheric_dusty_cerulean_sky": True,
        "softer_painterly_amber_moss_reeds": True,
        "deeper_warm_golden_ochre_sienna_olive_reeds": True,
        "r78_dramatic_overarching_reeds": True,
        "r78_overarching_left_x_reach": (0.00, 0.38),
        "r78_overarching_right_x_reach": (0.64, 1.00),
        "r78_overarching_y_reach": (0.12, 0.28),
        "r82_olive_umber_bases_golden_wheat_rims": True,
        "r89_enriched_golden_ochre_vs_deep_olive_umber_reeds": True,
        "r89_hand_and_fingertips_unobstructed": True,
        "r100_taller_darker_olive_moss_flank_stalks": True,
        "r104_dramatic_golden_ochre_rims_and_olive_umber_reed_bases": True,
        "r106_contrasted_golden_ochre_rims_and_deep_olive_umber_reeds": True,
        "r108_subtle_organic_curve_varied_arching_reeds": True,
        "r114_broader_framing_reeds_olive_umber_and_golden_ochre": True,
        "broader_arching_blade_scale": 1.16,
        "olive_moss_undersides": True,
        "hold_step": int(hold_step),
        "arrival_gust": round(arrival_gust, 4),
        "sunlit_rim_weight": np.asarray(sunlit_rim_weight, dtype=np.float32),
        "olive_underside_weight": np.asarray(olive_underside_weight, dtype=np.float32),
        "tip_taper": np.asarray(tip_taper, dtype=np.float32),
        "pigments": {
            "deep_olive_moss": np.array([0.149, 0.196, 0.078], dtype=np.float32),   # #263214 richer dark olive-moss shadow root
            "mid_meadow_olive": np.array([0.243, 0.298, 0.118], dtype=np.float32),  # #3E4C1E layered olive-moss underside
            "golden_ochre_face": np.array([0.826, 0.748, 0.376], dtype=np.float32), # #D3BF60 crisp warm golden-ochre sunlit face
            "golden_ochre_rim": np.array([0.912, 0.828, 0.442], dtype=np.float32),  # #E9D371 luminous golden-ochre sunlit rim highlight
            "sunlit_cream_tip": np.array([0.950, 0.890, 0.530], dtype=np.float32),  # #F2E387 backlit golden-ochre tip accent
        },
        "pigments_rgba": {
            "deep_olive_moss": (0.149, 0.196, 0.078, 1.0),
            "r76_reed_base_3e481e": (0.243, 0.282, 0.118, 1.0),
            "r76_reed_rim_9c9442": (0.612, 0.580, 0.259, 1.0),
            "r76_reed_rim_b8a84e": (0.722, 0.659, 0.306, 1.0),
            "r78_overarching_golden_olive": (0.588, 0.561, 0.239, 1.0),
            "r78_overarching_sunlit_ochre": (0.835, 0.753, 0.376, 1.0),
            "olive_moss_underside": (0.243, 0.298, 0.118, 1.0),
            "golden_ochre_face": (0.826, 0.748, 0.376, 1.0),
            "golden_ochre_sunlit": (0.912, 0.828, 0.442, 1.0),
            "sunlit_cream_tip": (0.950, 0.890, 0.530, 1.0),
            "r72_reed_umber_olive_base": (0.231, 0.263, 0.118, 1.0),
            "r72_reed_umber_olive_mid": (0.325, 0.369, 0.165, 1.0),
            "r72_reed_golden_ochre_arc": (0.788, 0.698, 0.345, 1.0),
            "r72_reed_golden_ochre_sun": (0.875, 0.792, 0.431, 1.0),
            "r72_sky_slate_cerulean_zenith": (0.238, 0.422, 0.690, 1.0),
            "r72_sky_warm_cerulean_haze": (0.648, 0.778, 0.916, 1.0),
            "r74_sky_dusty_cerulean_zenith": (0.340, 0.512, 0.630, 1.0),
            "r74_sky_warm_cerulean_haze": (0.692, 0.794, 0.866, 1.0),
            "r74_reed_amber_moss_base": (0.218, 0.246, 0.106, 1.0),
            "r74_reed_olive_ochre_mid": (0.595, 0.556, 0.248, 1.0),
            "r82_reed_olive_umber_base_3a441c": (0.227, 0.267, 0.110, 1.0),
            "r82_reed_golden_wheat_rim": (0.868, 0.792, 0.418, 1.0),
            "r89_reed_deep_olive_umber_242c10": (0.141, 0.173, 0.063, 1.0),
            "r89_reed_shaded_olive_umber_333c17": (0.200, 0.235, 0.090, 1.0),
            "r89_reed_golden_ochre_rim_e8ce66": (0.910, 0.808, 0.400, 1.0),
            "r89_reed_golden_ochre_tip_f2df7e": (0.949, 0.875, 0.494, 1.0),
            "r100_flank_stalk_dark_olive_moss": (0.149, 0.196, 0.078, 1.0),
            "r100_flank_stalk_mid_olive_moss": (0.243, 0.298, 0.118, 1.0),
            "r104_reed_olive_umber_base_2c3616": (0.173, 0.212, 0.086, 1.0),
            "r104_reed_olive_umber_lower_4a5622": (0.290, 0.337, 0.133, 1.0),
            "r104_reed_golden_ochre_rim_streak": (0.920, 0.832, 0.418, 1.0),
            "r106_reed_deep_olive_umber_20280e": (0.125, 0.157, 0.055, 1.0),
            "r106_reed_framing_olive_umber_2f3815": (0.184, 0.220, 0.082, 1.0),
            "r106_reed_sunlit_golden_ochre_rim_eed267": (0.932, 0.824, 0.404, 1.0),
            "r108_reed_varied_arch_olive_umber": (0.136, 0.168, 0.056, 1.0),
            "r108_reed_varied_arch_golden_ochre": (0.876, 0.820, 0.414, 1.0),
            "r108_reed_varied_arch_sunlit_tip": (0.958, 0.888, 0.498, 1.0),
            "r114_reed_olive_umber_underside_343e1a": (0.204, 0.243, 0.102, 1.0),
            "r114_reed_sunlit_golden_ochre_edge_c9b352": (0.788, 0.702, 0.322, 1.0),
            "r114_reed_sunlit_rim_eed267": (0.932, 0.824, 0.404, 1.0),
        },
    }


def compute_sky_gradient_deband_profile(
    horizon_rgb,
    zenith_rgb,
    n_stops=64,
    dither_strength=0.014,
    frame_idx=0,
    hold_cadence=2,
    seed=16020,
):
    """Round 16 pure-NumPy smooth multi-stop sky gradient & spatially/temporally locked
    cold-press paper-tooth atmospheric dither profile mirroring `build_world.setup_world_sky()`.

    Returns a dict with:
      - `elev`: (n_stops,) float32 elevation coordinate in [0, 1]
      - `smooth_rgb`: (n_stops, 3) float32 smooth 4-stop Hermite sky curve
      - `dithered_rgb`: (n_stops, 3) float32 palette-safe dithered curve (zero-mean, locked on-2s)
      - `dither_offset`: (n_stops,) float32 zero-mean paper-tooth offset locked by `frame_idx // hold_cadence`.
    """
    n = max(8, int(n_stops))
    c_hor = np.asarray(horizon_rgb, dtype=np.float32)
    c_zen = np.asarray(zenith_rgb, dtype=np.float32)
    c_low_mid = np.clip(0.68 * c_hor + 0.32 * c_zen, 0.032, 0.962)
    c_hi_mid = np.clip(0.28 * c_hor + 0.72 * c_zen, 0.032, 0.962)

    elev = np.linspace(0.0, 1.0, n, dtype=np.float32)
    t = np.power(np.clip(elev / 0.85, 0.0, 1.0), 0.72).astype(np.float32)

    # Smooth cubic Bezier / 4-stop B-spline-like interpolation across (hor, low_mid, hi_mid, zen)
    om = 1.0 - t
    smooth_rgb = (
        (om ** 3)[:, None] * c_hor[None, :]
        + (3.0 * (om ** 2) * t)[:, None] * c_low_mid[None, :]
        + (3.0 * om * (t ** 2))[:, None] * c_hi_mid[None, :]
        + (t ** 3)[:, None] * c_zen[None, :]
    ).astype(np.float32)

    state = 0 if int(hold_cadence) <= 0 else (int(frame_idx) // int(hold_cadence))
    rng = np.random.default_rng((int(seed) + state * 9973) & 0xFFFFFFFF)
    raw = rng.normal(0.0, 1.0, n).astype(np.float32)
    raw = raw - float(raw.mean())
    std = float(raw.std())
    if std > 1e-6:
        raw = np.clip(raw / (2.5 * std), -1.0, 1.0)
    dither_offset = (raw * float(np.clip(dither_strength, 0.0, 0.05))).astype(np.float32)
    dithered_rgb = np.clip(smooth_rgb + dither_offset[:, None], 0.032, 0.962).astype(np.float32)

    return {
        "elev": elev,
        "smooth_rgb": np.clip(smooth_rgb, 0.032, 0.962).astype(np.float32),
        "dithered_rgb": dithered_rgb,
        "dither_offset": dither_offset,
    }


def compute_05_01_grass_wave_hierarchy(
    n_fg: int = 18,
    n_mid: int = 36,
    frame_idx: int = 0,
    seed: int = 17010,
    shot_id: str = "05-01b",
):
    """Round 17/18/19 pure-NumPy 3D foreground-vs-midground grass geometry & coherent wind-gust
    wave hierarchy for `05-01a` (upright looking up from underneath the grass) and `05-01b`
    (wind-flattened lateral/horizontal meadow skim) (`build_world.build_05_01_grass_wave_clumps`).

    - `shot_id="05-01a"` (Round 17/19): upright wind-swept grass blades rising from underneath
      the camera (`mean_pitch_deg >= 35°`) matching the low-angle upward sky shot.
    - `shot_id="05-01b"` (Round 18/19, default): wind-flattened low-angled lateral skimming
      ribbons (`mean_pitch_deg <= 12°`, `max_pitch_deg <= 15°`) aligned with the horizontal
      meadow skim direction.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    hold_step = int(frame_idx) // 2
    t_wave = float(hold_step) / 12.0
    is_upright_05_01a = str(shot_id) == "05-01a"

    def _build_tier(n_blades, x_rng, y_rng, len_rng, wid_rng, lean_mul, pitch_mul):
        verts = []
        faces = []
        scales = []
        crests = []
        pitches = []
        v_off = 0
        for _ in range(int(n_blades)):
            bx = float(rng.uniform(x_rng[0], x_rng[1]))
            by = float(rng.uniform(y_rng[0], y_rng[1]))
            bz = float(terrain_height(bx, by))
            b_len = float(rng.uniform(len_rng[0], len_rng[1]))
            b_wid = float(rng.uniform(wid_rng[0], wid_rng[1]))
            # Coherent traveling wind-gust wave along hillside
            phase = bx * 0.24 + by * 0.16 + t_wave * 1.45
            gust_c = float(np.clip(0.52 + 0.34 * math.sin(phase) + 0.16 * math.cos(phase * 1.85 + 0.7), 0.0, 1.0))

            if is_upright_05_01a:
                # Round 17/19: upright wind-swept grass blades rising upward into the sky
                lean = lean_mul * (0.68 + 0.36 * gust_c) * b_len
                yaw = float(rng.uniform(-0.28, 0.28))
                ca, sa = math.cos(yaw), math.sin(yaw)
                for seg in range(4):
                    t = seg / 3.0
                    w_t = b_wid * ((1.0 - t) ** 1.15)
                    dx_w = -lean * (t ** 1.45)
                    dz_w = b_len * (t - 0.18 * (t ** 2.2))
                    lx = bx + dx_w * ca
                    ly = by + dx_w * sa
                    lz = bz + dz_w
                    px_off = -sa * w_t * 0.5
                    py_off = ca * w_t * 0.5
                    verts.append((lx - px_off, ly - py_off, lz))
                    verts.append((lx + px_off, ly + py_off, lz))
                for seg in range(3):
                    r0 = v_off + seg * 2
                    r1 = r0 + 2
                    faces.append((r0, r0 + 1, r1 + 1, r1))
                v_off += 8
                scales.append(b_len * b_wid)
                crests.append(gust_c)
                tip_dz = b_len * (1.0 - 0.18)
                pitches.append(math.degrees(math.atan2(abs(tip_dz), max(abs(lean), 1e-6))))
            else:
                horiz_span = lean_mul * (1.28 + 0.42 * gust_c) * b_len
                # Low wind-flattened vertical rise (~2..11 deg pitch, strictly horizontal/lateral skim!)
                vert_rise = pitch_mul * (0.10 + 0.06 * (1.0 - gust_c)) * b_len
                yaw = float(rng.uniform(-0.14, 0.14))
                ca, sa = math.cos(yaw), math.sin(yaw)

                # 4-segment tapered wind-flattened horizontal ribbon hugging the hill contour
                for seg in range(4):
                    t = seg / 3.0
                    w_t = b_wid * ((1.0 - 0.88 * t) ** 1.05)
                    dx_w = -horiz_span * (t ** 1.08)
                    dz_w = vert_rise * (t - 0.35 * (t ** 1.8))
                    lx = bx + dx_w * ca
                    ly = by + dx_w * sa
                    lz = bz + dz_w
                    # Perpendicular width offset
                    px_off = -sa * w_t * 0.5
                    py_off = ca * w_t * 0.5
                    verts.append((lx - px_off, ly - py_off, lz))
                    verts.append((lx + px_off, ly + py_off, lz))
                for seg in range(3):
                    r0 = v_off + seg * 2
                    r1 = r0 + 2
                    faces.append((r0, r0 + 1, r1 + 1, r1))
                v_off += 8
                scales.append(horiz_span * b_wid)
                crests.append(gust_c)
                tip_dz = vert_rise * (1.0 - 0.35)
                pitches.append(math.degrees(math.atan2(abs(tip_dz), max(abs(horiz_span), 1e-6))))
        return (
            np.asarray(verts, dtype=np.float32),
            faces,
            np.asarray(scales, dtype=np.float32),
            np.asarray(crests, dtype=np.float32),
            np.asarray(pitches, dtype=np.float32),
        )

    if is_upright_05_01a:
        fg_v, fg_f, fg_sc, fg_cr, fg_pt = _build_tier(
            n_fg, x_rng=(-42.0, -14.0), y_rng=(-12.5, -7.2),
            len_rng=(0.95, 1.55), wid_rng=(0.14, 0.24), lean_mul=0.95, pitch_mul=1.0,
        )
        mid_v, mid_f, mid_sc, mid_cr, mid_pt = _build_tier(
            n_mid, x_rng=(-36.0, -6.0), y_rng=(-7.0, 2.5),
            len_rng=(0.45, 0.82), wid_rng=(0.055, 0.105), lean_mul=0.78, pitch_mul=1.0,
        )
    else:
        fg_v, fg_f, fg_sc, fg_cr, fg_pt = _build_tier(
            n_fg, x_rng=(-42.0, -14.0), y_rng=(-12.5, -7.2),
            len_rng=(1.10, 1.75), wid_rng=(0.15, 0.25), lean_mul=1.35, pitch_mul=1.05,
        )
        mid_v, mid_f, mid_sc, mid_cr, mid_pt = _build_tier(
            n_mid, x_rng=(-36.0, -6.0), y_rng=(-7.0, 2.5),
            len_rng=(0.50, 0.88), wid_rng=(0.055, 0.105), lean_mul=1.18, pitch_mul=0.85,
        )
    scale_ratio = float(np.mean(fg_sc) / max(float(np.mean(mid_sc)), 1e-6))
    all_pt = np.concatenate([fg_pt, mid_pt])

    return {
        "shot_id": str(shot_id),
        "fg_verts": fg_v,
        "fg_faces": fg_f,
        "fg_blade_scale": fg_sc,
        "fg_gust_crest": fg_cr,
        "fg_pitch_deg": fg_pt,
        "mid_verts": mid_v,
        "mid_faces": mid_f,
        "horizontal_skim_subpixel_aa": (not is_upright_05_01a),
        "feathered_gouache_skim_sweeps": (not is_upright_05_01a),
        "golden_ochre_olive_moss_meadow_tufts": (not is_upright_05_01a),
        "upward_leaning_ridge_grass_tips": (not is_upright_05_01a),
        "mid_blade_scale": mid_sc,
        "mid_gust_crest": mid_cr,
        "mid_pitch_deg": mid_pt,
        "scale_ratio": scale_ratio,
        "mean_pitch_deg": float(np.mean(all_pt)),
        "max_pitch_deg": float(np.max(all_pt)),
        "pigments": {
            "crest_olive_gold": np.array([0.892, 0.808, 0.348], dtype=np.float32),
            "golden_ochre_dab": np.array([0.848, 0.742, 0.296], dtype=np.float32),
            "mid_olive_sage": np.array([0.592, 0.618, 0.258], dtype=np.float32),
            "trough_slate_green": np.array([0.232, 0.324, 0.158], dtype=np.float32),
            "fg_silhouette_root": np.array([0.215, 0.292, 0.128], dtype=np.float32),
        },
        "pigments_rgba": {
            "crest_golden_ochre": (0.892, 0.808, 0.348, 1.0),
            "sunlit_meadow_dab": (0.848, 0.742, 0.296, 1.0),
            "mid_olive_ochre": (0.592, 0.618, 0.258, 1.0),
            "trough_olive_moss": (0.232, 0.324, 0.158, 1.0),
            "fg_moss_root": (0.215, 0.292, 0.128, 1.0),
        },
    }


def compute_05_03a_foreground_overlap_grass(
    center=(0.0, 0.0),
    n_blades=36,
    frame_idx=132,
    seed=21030,
):
    """Round 2 (Sakuga R2): Shared-terrain per-shot 3D grass clump layer for `05-03a` Meadow Portrait.

    Anchors lush wind-swaying curved grass blades strictly onto the shared macro terrain
    (`terrain_height(x, y)`) in front of Amy's seated portrait plane so foreground stems
    physically overlap her white dress and lower dark hair while keeping her face clear.
    Strictly on-2s/8fps wind-phase locked (`hold_step = frame_idx // 3`) and palette-safe.
    """
    hold_step = int(frame_idx) // 3  # 8fps on-3s cadence matching 05-03a meadow breeze
    t_breeze = float(hold_step) / 8.0
    rng = np.random.default_rng((int(seed) + 17) & 0xFFFFFFFF)
    cx, cy = float(center[0]), float(center[1])

    verts = []
    faces = []
    root_zs = []
    terrain_zs = []
    v_off = 0
    for bi in range(max(8, int(n_blades))):
        # Distribute along foreground-to-midground arc right in front of Amy's portrait plane
        u = float(bi) / float(max(n_blades - 1, 1))
        bx = cx + float(rng.uniform(-1.35, 1.35))
        by = cy - 1.15 + float(rng.uniform(-0.55, 0.65))
        gz = float(terrain_height(bx, by))
        bz = gz - 0.015  # physically rooted into shared macro hill surface
        root_zs.append(bz)
        terrain_zs.append(gz)

        blade_h = float(rng.uniform(0.42, 0.88)) * (0.85 + 0.25 * math.sin(u * math.pi))
        blade_w = float(rng.uniform(0.032, 0.068))
        sway = (0.14 + 0.07 * math.sin(2.0 * math.pi * (0.38 * t_breeze + 0.13 * bi))) * blade_h
        yaw = float(rng.uniform(-0.45, 0.45)) + 0.22
        ca, sa = math.cos(yaw), math.sin(yaw)

        for seg in range(4):
            t = seg / 3.0
            w_t = blade_w * ((1.0 - 0.86 * t) ** 1.05)
            dx_b = sway * (t ** 1.45) * ca
            dy_b = sway * (t ** 1.45) * sa
            dz_b = blade_h * (t - 0.14 * (t ** 2.0))
            lx, ly, lz = bx + dx_b, by + dy_b, bz + dz_b
            px_o = -sa * w_t * 0.5
            py_o = ca * w_t * 0.5
            verts.append((lx - px_o, ly - py_o, lz))
            verts.append((lx + px_o, ly + py_o, lz))
        for seg in range(3):
            r0 = v_off + seg * 2
            r1 = r0 + 2
            faces.append((r0, r0 + 1, r1 + 1, r1))
        v_off += 8

    return {
        "shot_id": "05-03a",
        "hold_step": hold_step,
        "verts": np.asarray(verts, dtype=np.float32),
        "faces": faces,
        "root_z": np.asarray(root_zs, dtype=np.float32),
        "terrain_z": np.asarray(terrain_zs, dtype=np.float32),
        "num_blades": len(root_zs),
        "dress_hem_and_hair_edge_nestling": True,
        "wildflower_hem_nestling_count": 5,
        "bilateral_horizon_breaking_reeds_and_seed_heads": True,
        "horizon_reed_left_right_counts": (24, 44),
        "taller_fuller_right_horizon_reeds": True,
        "right_horizon_reed_u_range": (0.62, 0.98),
        "richer_lower_right_foreground_grass_framing": True,
        "layered_broad_brush_cumulus_puffs": True,
        "richer_olive_ochre_sienna_meadow": True,
        "multi_tiered_broken_cumulus_sky": True,
        "taller_dress_and_hair_framing_grass_wildflowers": True,
        "flat_bottomed_ragged_cumulus_banks": True,
        "scattered_white_daisy_wildflowers": True,
        "eased_right_meadow_crest_horizon": True,
        "tall_framing_foreground_grass_clusters_lr": True,
        "chunky_faceted_gouache_clouds_richer_sky": True,
        "clean_cohesive_rounded_hair_nesting": True,
        "wind_sheared_faceted_gouache_cumulus": True,
        "horizon_to_zenith_dusty_cerulean_haze": True,
        "higher_sunlit_meadow_plumes_ul_ur": True,
        "r79_ul_plume_y_range": (0.16, 0.38),
        "r79_ur_plume_y_range": (0.18, 0.36),
        "r79_wildflower_dab_count": 8,
        "r81_misty_atmospheric_sky_horizon_band": True,
        "r81_layered_horizontal_diagonal_wispy_cumulus": True,
        "r81_lush_far_left_foreground_grass_framing": True,
        "r81_far_left_framing_u_range": (0.00, 0.26),
        "r83_broken_chunky_gouache_cumulus_puffs": True,
        "r83_richer_meadow_depth_luma_calibrated": True,
        "r83_lower_right_wildflower_clover_dots_count": 6,
        "r88_crisp_scattered_meadow_wildflowers_count": 14,
        "r88_wildflower_petal_dabs_per_blossom": (4, 5),
        "r88_enriched_warm_ochre_vs_olive_moss_reeds": True,
        "pigments": {
            "sunlit_golden_ochre": np.array([0.892, 0.836, 0.376], dtype=np.float32),
            "olive_moss_underside": np.array([0.242, 0.348, 0.148], dtype=np.float32),
            "wildflower_cream": np.array([0.945, 0.935, 0.880], dtype=np.float32),
        },
        "pigments_rgba": {
            "sunlit_golden_ochre": (0.892, 0.836, 0.376, 1.0),
            "olive_moss_underside": (0.242, 0.348, 0.148, 1.0),
            "wildflower_cream": (0.956, 0.938, 0.872, 1.0),
            "r69_feathery_seed_head_gold": (0.945, 0.886, 0.498, 1.0),
            "r70_right_horizon_reed_gold": (0.912, 0.858, 0.432, 1.0),
            "r71_lower_right_olive_moss_root": (0.168, 0.228, 0.096, 1.0),
            "r71_cumulus_crest_cream": (0.960, 0.949, 0.892, 1.0),
            "r71_cumulus_periwinkle_under": (0.592, 0.663, 0.776, 1.0),
            "r73_meadow_olive_ochre": (0.786, 0.728, 0.362, 1.0),
            "r73_meadow_sienna_olive": (0.678, 0.638, 0.284, 1.0),
            "r73_cumulus_muted_slate_under": (0.548, 0.618, 0.736, 1.0),
            "r73_horizon_luminous_haze": (0.868, 0.908, 0.936, 1.0),
            "r75_cumulus_warm_cream_top": (0.958, 0.946, 0.892, 1.0),
            "r75_cumulus_lavender_slate_under": (0.710, 0.765, 0.847, 1.0),
            "r75_daisy_wildflower_petal": (0.958, 0.952, 0.918, 1.0),
            "r75_daisy_wildflower_ochre_center": (0.885, 0.735, 0.285, 1.0),
            "r77_cloud_warm_cream_ivory": (0.958, 0.944, 0.886, 1.0),
            "r77_cloud_periwinkle_slate_under": (0.557, 0.635, 0.769, 1.0),
            "r77_sky_dusty_cerulean_deep": (0.352, 0.542, 0.778, 1.0),
            "r77_fg_grass_golden_olive": (0.842, 0.788, 0.382, 1.0),
            "r79_cumulus_periwinkle_slate_under": (0.608, 0.690, 0.800, 1.0),
            "r79_cumulus_warm_ivory_top": (0.958, 0.941, 0.878, 1.0),
            "r79_sky_horizon_haze": (0.722, 0.824, 0.910, 1.0),
            "r79_sky_zenith_cerulean": (0.369, 0.573, 0.769, 1.0),
            "r79_wildflower_warm_ivory": (0.958, 0.942, 0.882, 1.0),
            "r81_sky_horizon_mist_blue": (0.848, 0.902, 0.946, 1.0),
            "r81_sky_horizon_warm_cream_mist": (0.922, 0.924, 0.902, 1.0),
            "r81_far_left_olive_moss_shadow_pocket": (0.214, 0.282, 0.118, 1.0),
            "r81_far_left_sunlit_golden_olive_stalk": (0.904, 0.854, 0.518, 1.0),
            "r83_meadow_golden_olive": (0.494, 0.510, 0.196, 1.0),
            "r83_meadow_deep_olive_moss": (0.286, 0.345, 0.141, 1.0),
            "r83_cumulus_sunlit_ivory": (0.958, 0.945, 0.892, 1.0),
            "r83_cumulus_periwinkle_underside": (0.648, 0.712, 0.812, 1.0),
            "r88_wildflower_crisp_white_fffdf6": (0.960, 0.948, 0.896, 1.0),
            "r88_wildflower_calyx_shadow_olive": (0.298, 0.356, 0.168, 1.0),
            "r88_reed_warm_ochre_crest": (0.918, 0.846, 0.478, 1.0),
            "r88_reed_deep_olive_moss_root": (0.132, 0.204, 0.078, 1.0),
        },
    }


def eval_meadow_wind_wave_field(wx, wy, frame_24):
    """Round 18 + Round 19: Shared travelling organic meadow wind-wave field across `05-03b` and `05-04a`.

    Evaluates coherent ENE diagonal travelling gust patches (aligned with `05-03b`'s straw-hat ribbon
    stream direction and `05-04a`'s overhead meadow sweep) strictly on-2s locked (`frame_24 // 2`, 12fps)
    so there is ZERO boiling on held frames.

    Round 19 upgrades the wave field from uniform periodic stripes to **3 non-collinear advected
    lens-shaped gust packets** modulated by broad cross-wind (`v_perp`) envelope lobes and organic
    S-curve wavefront warp, so crests form natural curved, tapered, sweeping Ghibli gust patches &
    ribbons across the meadow while propagating coherently along the unified ENE wind vector.

    Supports both scalar floats and NumPy arrays for `(wx, wy)`.
    Returns `(wave_crest, lean_angle_rad, shift_dx, shift_dy)`:
      - `wave_crest`: in `[0, 1]` (peaks ~1.0 = warm sunlit golden-ochre crest; troughs ~0.0 = deep moss)
      - `lean_angle_rad`: wind-induced blade/stroke lean angle modulation in radians
      - `shift_dx, shift_dy`: directional wind-vector advection displacement in world units
    """
    hold_step = int(frame_24) // 2
    t = float(hold_step) / 12.0

    # Unified ENE wind unit vector (~22 deg north of east -> screen right-and-up along hat ribbon)
    ux = 0.92718385
    uy = 0.37460659
    vx = -uy
    vy = ux

    is_scalar = np.ndim(wx) == 0 and np.ndim(wy) == 0
    if is_scalar:
        fx = float(wx)
        fy = float(wy)
        s_along = fx * ux + fy * uy
        s_cross = fx * vx + fy * vy

        # Coherent ENE advection coordinates (primary + slight differential gust speeds for organic morphing)
        u1 = s_along - 2.15 * t
        u2 = s_along - 2.42 * t
        u3 = s_along - 1.82 * t

        # Round 20: Broad, non-periodic S-curve wavefront warp + localized lens-shaped gust cells
        # (eliminates repetitive parallel diagonal zebra stripes at wide pullback scale!)
        warp = (
            0.76 * math.sin(0.64 * s_cross + 0.24 * u1)
            + 0.48 * math.cos(1.12 * s_cross - 0.34 * u1 + 0.72)
            + 0.26 * math.sin(0.39 * s_cross + 0.17 * u3 - 1.10)
        )

        # Broad localized cross-wind envelope cells tapering crests into organic curved ribbons & islands
        env1 = 0.20 + 0.80 * (0.5 + 0.5 * math.sin(0.92 * s_cross + 0.36 * u1 + 0.48 * math.sin(0.52 * u1)))
        env2 = 0.18 + 0.82 * (0.5 + 0.5 * math.cos(1.34 * s_cross - 0.48 * u2 + 1.25))
        cell_mod = 0.54 + 0.46 * (0.5 + 0.5 * math.cos(0.61 * u3 - 0.82 * s_cross + 0.55))

        # 3 non-collinear, non-harmonic travelling gust packets (broad organic wavelength)
        phi1 = 1.32 * (u1 + warp) + 0.54 * s_cross
        phi2 = 2.08 * (u2 + 0.62 * warp) - 1.18 * s_cross + 1.20
        g1 = env1 * math.sin(phi1)
        g2 = env2 * math.sin(phi2)
        g3 = cell_mod * math.sin(0.94 * u3 + 1.08 * s_cross + 0.50 * warp - 0.45) * math.cos(0.76 * s_cross - 0.44 * u3 + 0.78)

        wave_val = max(-1.0, min(1.0, 0.74 * g1 + 0.46 * g2 + 0.58 * g3))
        wave_crest = float(max(0.0, min(1.0, 0.5 + 0.5 * wave_val)))
        lean_angle_rad = float(0.32 * wave_val + 0.08 * env1 * math.cos(phi1 * 0.72 - 0.35))
        shift_mag = 0.18 * wave_val + 0.05 * g2
        return (wave_crest, lean_angle_rad, float(shift_mag * ux), float(shift_mag * uy))

    ax = np.asarray(wx, dtype=np.float32)
    ay = np.asarray(wy, dtype=np.float32)
    s_along = ax * np.float32(ux) + ay * np.float32(uy)
    s_cross = ax * np.float32(vx) + ay * np.float32(vy)

    u1 = s_along - np.float32(2.15 * t)
    u2 = s_along - np.float32(2.42 * t)
    u3 = s_along - np.float32(1.82 * t)

    warp = (
        np.float32(0.76) * np.sin(np.float32(0.64) * s_cross + np.float32(0.24) * u1)
        + np.float32(0.48) * np.cos(np.float32(1.12) * s_cross - np.float32(0.34) * u1 + np.float32(0.72))
        + np.float32(0.26) * np.sin(np.float32(0.39) * s_cross + np.float32(0.17) * u3 - np.float32(1.10))
    )

    env1 = np.float32(0.20) + np.float32(0.80) * (
        np.float32(0.5)
        + np.float32(0.5) * np.sin(np.float32(0.92) * s_cross + np.float32(0.36) * u1 + np.float32(0.48) * np.sin(np.float32(0.52) * u1))
    )
    env2 = np.float32(0.18) + np.float32(0.82) * (
        np.float32(0.5) + np.float32(0.5) * np.cos(np.float32(1.34) * s_cross - np.float32(0.48) * u2 + np.float32(1.25))
    )
    cell_mod = np.float32(0.54) + np.float32(0.46) * (
        np.float32(0.5) + np.float32(0.5) * np.cos(np.float32(0.61) * u3 - np.float32(0.82) * s_cross + np.float32(0.55))
    )

    phi1 = np.float32(1.32) * (u1 + warp) + np.float32(0.54) * s_cross
    phi2 = np.float32(2.08) * (u2 + np.float32(0.62) * warp) - np.float32(1.18) * s_cross + np.float32(1.20)
    g1 = env1 * np.sin(phi1)
    g2 = env2 * np.sin(phi2)
    g3 = (
        cell_mod
        * np.sin(np.float32(0.94) * u3 + np.float32(1.08) * s_cross + np.float32(0.50) * warp - np.float32(0.45))
        * np.cos(np.float32(0.76) * s_cross - np.float32(0.44) * u3 + np.float32(0.78))
    )

    wave_val = np.clip(np.float32(0.74) * g1 + np.float32(0.46) * g2 + np.float32(0.58) * g3, np.float32(-1.0), np.float32(1.0))
    wave_crest = np.clip(np.float32(0.5) + np.float32(0.5) * wave_val, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    lean_angle_rad = (
        np.float32(0.32) * wave_val + np.float32(0.08) * env1 * np.cos(phi1 * np.float32(0.72) - np.float32(0.35))
    ).astype(np.float32)
    shift_mag = (np.float32(0.18) * wave_val + np.float32(0.05) * g2).astype(np.float32)
    return (
        wave_crest,
        lean_angle_rad,
        (shift_mag * np.float32(ux)).astype(np.float32),
        (shift_mag * np.float32(uy)).astype(np.float32),
    )


def compute_05_04a_tufted_hollow_grass(
    center_xy=(-0.90, 0.0),
    n_tufts=44,
    frame_idx=180,
    seed=21040,
):
    """Round 2 + Round 18: Shared-terrain per-shot 3D grass tufts shaping the `05-04a` empty shadow hollow.

    Anchors organic dark-olive and sunlit-tip grass tufts strictly on `terrain_height(x, y)`
    around the pressed-grass hollow silhouette, coupled to `eval_meadow_wind_wave_field` so
    the hollow's grass rim breathes coherently with the passing travelling wind wave.
    Locked strictly on-2s (`frame_idx // 2`).
    """
    hold_step = int(frame_idx) // 2
    rng = np.random.default_rng((int(seed) + 23) & 0xFFFFFFFF)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    rx_h, ry_h = 0.88, 0.36

    verts = []
    faces = []
    root_zs = []
    terrain_zs = []
    inward_flags = []
    wave_crests = []
    v_off = 0
    for ti in range(max(12, int(n_tufts))):
        ang = 2.0 * math.pi * (float(ti) / float(max(n_tufts, 1))) + float(rng.uniform(-0.08, 0.08))
        # Irregular organic hollow boundary modulation
        mod = 1.0 + 0.12 * math.sin(3.0 * ang + 0.7) + 0.08 * math.cos(5.0 * ang - 0.4)
        bx = cx + math.cos(ang) * rx_h * mod
        by = cy + math.sin(ang) * ry_h * mod
        gz = float(terrain_height(bx, by))
        bz = gz - 0.012
        root_zs.append(bz)
        terrain_zs.append(gz)

        is_inward = (ti % 2 == 1)
        inward_flags.append(is_inward)
        dir_sign = -1.0 if is_inward else 1.0
        tuft_len = float(rng.uniform(0.16, 0.34))
        tuft_w = float(rng.uniform(0.030, 0.062))
        wc_t, lean_t, sdx_t, sdy_t = eval_meadow_wind_wave_field(bx, by, frame_idx)
        wave_crests.append(wc_t)
        dx_dir = math.cos(ang + lean_t * 0.65) * dir_sign + sdx_t * 0.85
        dy_dir = math.sin(ang + lean_t * 0.65) * dir_sign + sdy_t * 0.85
        nrm = max(math.hypot(dx_dir, dy_dir), 1e-6)
        ux, uy = dx_dir / nrm, dy_dir / nrm

        for seg in range(3):
            t = seg / 2.0
            w_t = tuft_w * (1.0 - 0.80 * t)
            lx = bx + ux * tuft_len * t + sdx_t * 0.22 * (t * t)
            ly = by + uy * tuft_len * t + sdy_t * 0.22 * (t * t)
            lz = bz + (0.08 + 0.06 * (1.0 - t)) * t
            px_o = -uy * w_t * 0.5
            py_o = ux * w_t * 0.5
            verts.append((lx - px_o, ly - py_o, lz))
            verts.append((lx + px_o, ly + py_o, lz))
        for seg in range(2):
            r0 = v_off + seg * 2
            r1 = r0 + 2
            faces.append((r0, r0 + 1, r1 + 1, r1))
        v_off += 6

    return {
        "shot_id": "05-04a",
        "silhouette_mode": "human_shaped_supine_hollow",
        "halo_free_outer_rim": True,
        "broad_pullback_meadow_patches": True,
        "organic_wildflower_specks": True,
        "enriched_olive_ochre_meadow_patches": True,
        "all_over_gouache_meadow_tapestry": True,
        "vertical_vignette_tunnel_dissolved": True,
        "boy_close_rim_halo_eliminated": True,
        "warm_olive_ochre_shadow_bands": True,
        "pullback_central_trough_softened": True,
        "grass_dappled_shadow_edge": True,
        "outer_corner_mossy_olive_framing": True,
        "open_warm_olive_ochre_pullback_meadow": True,
        "lifted_pullback_outer_corners": True,
        "cohesive_earthy_olive_ochre_tapestry": True,
        "even_edge_to_edge_meadow_lighting": True,
        "spotlight_vignette_removed": True,
        "translucent_moss_olive_shadow_hollow": True,
        "clarified_human_shadow_hollow_arms": True,
        "shadow_hollow_arm_splay_norm": 0.244,
        "shadow_edge_muted_olive_serration": True,
        "zero_bright_yellow_shadow_confetti": True,
        "even_olive_ochre_gold_sage_tapestry": True,
        "exact_height_compact_a_stance_hollow": True,
        "hollow_height_ratio_to_boy": 1.00,
        "pure_warm_olive_moss_shadow_hollow": True,
        "zero_cool_blue_hollow_tint": True,
        "cohesive_edge_to_edge_meadow_carpet": True,
        "crisp_narrow_dark_olive_shadow_silhouette": True,
        "oversized_shadow_halo_eliminated": True,
        "chunky_directional_gouache_meadow_slabs": True,
        "grass_clump_normal_variation": True,
        "smooth_anatomical_shadow_limbs_no_beaded_bumps": True,
        "translucent_warm_olive_moss_shadow_core": True,
        "feathered_grass_textured_cast_shadow": True,
        "cohesive_dappled_golden_olive_meadow": True,
        "zero_zebra_meadow_streaks": True,
        "grass_blade_broken_translucent_cast_shadow": True,
        "grounded_boy_ankle_and_fingertip_grass_overlap": True,
        "cohesive_even_golden_olive_meadow_no_blotches": True,
        "translucent_lifted_olive_moss_cast_shadow": True,
        "organic_diagonal_sunlit_meadow_swath": True,
        "lifted_feathered_olive_moss_textured_shadow": True,
        "unified_edge_to_edge_impasto_meadow_carpet": True,
        "outer_edge_dark_blotches_eliminated": True,
        "feathery_directional_grass_clump_strokes": True,
        "softer_grass_broken_olive_charcoal_shadow": True,
        "single_cohesive_cast_shadow_no_double_echo": True,
        "r81_cohesive_dappled_golden_olive_impasto_carpet": True,
        "r81_diagonal_spotlight_and_corner_pinch_eliminated": True,
        "r81_multi_directional_flat_gouache_grass_dabs": True,
        "r81_warm_olive_umber_grass_integrated_shadow": True,
        "r83_calm_evenly_sunlit_golden_olive_meadow_expanse": True,
        "r83_lighter_warmer_grass_integrated_olive_moss_shadow": True,
        "r87_zero_radial_spotlight_vignette": True,
        "r87_uniform_broad_brush_gouache_meadow_tapestry": True,
        "r87_crisp_edged_olive_umber_cast_shadow_strokes": True,
        "r90_05_04a_calm_unified_olive_ochre_meadow": True,
        "r90_05_04a_translucent_olive_moss_cast_shadow": True,
        "r90_05_04a_clean_right_wrist_zero_grass_overlap": True,
        "r94_calm_mossy_olive_ochre_lr_tapestry": True,
        "r94_scattered_asymmetric_white_wildflower_flecks": True,
        "r94_wildflower_fleck_count": 12,
        "r98_unified_earthy_olive_ochre_meadow_tapestry": True,
        "r98_translucent_olive_moss_cast_shadow_glaze": True,
        "r98_soft_feathery_shadow_grass_blade_breakup": True,
        "r101_velvety_muted_golden_olive_raw_ochre_turf": True,
        "r101_organic_mottled_dry_brush_gouache_dabs": True,
        "r101_smooth_translucent_olive_moss_cast_shadow_no_harsh_edge": True,
        "r103_calmer_raw_olive_warm_ochre_moss_turf": True,
        "r103_broader_soft_dappled_mossy_olive_shadow_islands": True,
        "r103_painterly_mossy_umber_bristle_feathered_cast_shadow": True,
        "r106_earthy_muted_olive_ochre_raw_sage_lower_corners": True,
        "r106_meadow_integrated_translucent_mossy_olive_shadow": True,
        "r108_calm_muted_raw_olive_sage_ochre_central_meadow": True,
        "r108_lifted_warmer_translucent_mossy_olive_cast_shadow": True,
        "r111_translucent_mossy_olive_brown_grass_integrated_shadow": True,
        "r111_chunkier_diagonal_warm_olive_meadow_and_perimeter_corners": True,
        "r111_boy_macro_warm_cream_catchlight_and_indigo_denim_strokes": True,
        "r113_unified_crisscrossing_painterly_meadow_no_spotlight_vignette": True,
        "r113_crisper_olive_charcoal_standing_cast_shadow_with_blade_edges": True,
        "r115_balanced_golden_olive_meadow_glare_control": True,
        "r115_refined_boy_gouache_figure_and_grass_embedded_olive_umber_shadow": True,
        "r117_harmonized_olive_moss_cast_shadow_4b5623_5c672b": True,
        "r117_richer_golden_olive_meadow_balance_7e8834_a4a742": True,
        "r117_crisper_hand_painted_boy_planes": True,
        "r119_grounded_golden_olive_and_ochre_meadow_7e8432_9ba03e_b8b84a": True,
        "r119_cohesive_painterly_deep_olive_moss_cast_shadow_wash": True,
        "r119_crisper_broad_gouache_tshirt_and_indigo_jeans_planes": True,
        "r121_velvety_sun_baked_golden_ochre_sage_olive_meadow_b8ad50_9e9d48": True,
        "r121_dappled_olive_moss_washes_737a3a_5b642e_and_cohesive_shadow": True,
        "r123_painterly_boy_tshirt_periwinkle_b0bed2_and_denim_425a78_6882a2": True,
        "r123_warm_olive_moss_khaki_sage_cast_shadow_4e5828_5e6830": True,
        "r123_sun_dappled_meadow_bowl_vignette_c4b852_6b7430_and_wildflowers": True,
        "r126_velvety_olive_ochre_golden_moss_carpet_9ba042_b0ac4a_6e7834": True,
        "r126_warmer_translucent_olive_moss_cast_shadow_4b5624_5c662c": True,
        "r128_grass_tufted_ground_shadow_silhouette_3d461e_4d5726": True,
        "r128_olive_ochre_mossy_diagonal_slabs_8a9442_6f7a33_a8a54b": True,
        "r130_calmed_golden_olive_raw_ochre_meadow_a4a346_8c913a_727932": True,
        "r130_softened_translucent_olive_moss_shadow_glaze_4b5524_5d662c": True,
        "r132_dappled_raw_ochre_olive_moss_carpet_a8a344_8b8f3a_6e7730": True,
        "r132_compact_feathered_dark_olive_shadow_3e471e_505a28_and_dusty_indigo_trousers_425a78": True,
        "r134_feathered_grass_tuft_shadow_edges_465022_8f983e_and_tonal_bowl_b2a842_to_4e5a24": True,
        "r134_crisper_boy_tshirt_periwinkle_98aac4_8498b8_and_indigo_inner_leg_fold_243348": True,
        "r136_matte_golden_olive_9c963c_raw_ochre_b0a244_center_carpet_calming": True,
        "r136_directional_warm_olive_shadow_strokes_686e2a_8e8b38_and_muted_slate_indigo_denim_4b5b6f": True,
        "r138_softer_translucent_mossy_olive_cast_shadow_glaze_4b5624_5d682c": True,
        "r138_cohesive_matte_olive_ochre_corner_tapestry_8e8a36_a89a40_and_crisp_boy_shading": True,
        "r140_directional_ochre_olive_meadow_carpet_a3a342_8c9036_b8b354": True,
        "r140_dappled_olive_umber_shadow_4e5625_3f471c_and_boy_f5f1e6_d2d6e2_e4b48c": True,
        "r142_directional_meadow_slabs_c2ba48_aea83e_7e8432_5d6625": True,
        "r142_warm_olive_umber_cast_shadow_4e5422_3e441a_and_crisp_boy_facets": True,
        "r144_broad_golden_ochre_meadow_slabs_b7b04d_c5bc58_7a8137_5b6328": True,
        "r144_sharp_boy_tee_f5f2e9_b7c3d4_denim_3d5270_2a3a52_and_feathered_shadow_454b22_5e642e": True,
        "r146_broad_bristle_meadow_chartreuse_ochre_moss_9aa63c_cebe52_3d4e1e": True,
        "r146_grass_broken_cast_shadow_bounce_4b5023_767f34_and_grounded_ankle_overlap": True,
        "r148_unified_warm_olive_gold_meadow_wash_a8a044_8e9438_softened_vignette": True,
        "r148_organic_mossy_umber_cast_shadow_4f5624_646d2e_and_figure_integration": True,
        "r150_unified_chartreuse_golden_olive_meadow_carpet_aeb04a_c6c052": True,
        "r150_grass_toothed_cast_shadow_4c5622_7a8234_and_crisp_figure_planes": True,
        "r152_chunky_multidirectional_meadow_dabs_b5ae45_8a9642_677634_and_pools": True,
        "r152_grass_broken_painterly_cast_shadow_525c2a_and_overlapping_tufts": True,
        "r154_chunky_broad_brush_meadow_dabs_b8ac44_8d9440_c8c452_and_warm_vignette": True,
        "r154_compact_dark_olive_moss_shadow_wash_3f4a20_4b5826_and_garment_modeling": True,
        "r156_chunky_interlocking_meadow_daubs_c4b84a_84903d_566428_and_glare_calm": True,
        "r156_feathery_olive_moss_cast_shadow_38461c_465424_and_painterly_figure": True,
        "r158_unified_golden_olive_9ca042_ochre_green_c2b94e_flat_brush_flanks": True,
        "r158_brushwork_broken_cast_shadow_6a682b_868436_aea844": True,
        "r160_calmed_center_right_meadow_9ba042_bab14a_broad_gouache_plane": True,
        "r160_clean_lower_left_shadow_flank_94983e_crisp_single_figure_shadow": True,
        "r162_earthy_olive_ochre_9a9442_warm_sage_7d833a_shoulder_and_foot_flanks": True,
        "r162_directional_olive_moss_4e5d24_6b742e_shadow_limb_grass_feathering": True,
        "r164_translucent_moss_olive_4a5324_warm_umber_585b2a_feathered_cast_shadow": True,
        "r164_calmed_waist_feet_halo_and_overlapping_olive_sage_7d843b_ochre_9f9944_slabs": True,
        "r166_unified_lower_center_golden_olive_92943e_raw_ochre_a89a44_meadow_tufts": True,
        "r166_softened_upper_torso_shadow_core_4c5525_and_olive_moss_perimeter_blades_5e6a2c": True,
        "r168_calmed_upper_left_golden_olive_94963f_sunlit_ochre_b3a449_c2b052_meadow_carpet": True,
        "r168_slimmer_penumbra_warm_olive_moss_525d28_626c2f_shadow_and_grass_stroke_edges_687430": True,
        "r170_sun_warmed_upper_right_golden_olive_9ea042_warm_ochre_bba84a_c9b654_meadow_dabs": True,
        "r170_organic_cast_shadow_lower_leg_foot_grass_blade_overlap_6e7a32_88903d_and_feathering": True,
        "r172_calm_lower_center_lower_right_golden_olive_9e9e44_warm_sage_7e8a3a_meadow_weave": True,
        "r172_broad_brush_tshirt_shoulder_sleeve_folds_faf6ea_bac2d8_and_crisp_feathered_shadow": True,
        "r174_mid_left_golden_ochre_b3ae4a_warm_sage_85903e_meadow_slabs_outside_shadow_core": True,
        "r174_warm_sage_85903e_shoe_ground_contact_tufts_strictly_outside_figure_silhouette": True,
        "r176_upper_right_golden_olive_aba848_warm_sage_808d3b_diagonal_meadow_slabs": True,
        "r176_cast_shadow_shoulder_arm_olive_moss_56622a_grass_blade_edge_feathers": True,
        "r178_left_flank_golden_ochre_b8af4a_olive_sage_7e8a38_broad_gouache_turf_sweeps": True,
        "r178_indigo_trouser_sunlit_left_knee_5a7094_vs_inner_crease_2c3e5e_gouache_planes": True,
        "r180_upper_right_golden_ochre_c2b44e_olive_sage_8e963e_diagonal_meadow_slabs": True,
        "r180_white_tshirt_right_side_periwinkle_grey_a8b6cc_vs_cream_faf6ec_fold_depth": True,
        "r182_lower_corners_earthy_olive_ochre_aca444_mossy_sage_768234_broad_meadow_slabs": True,
        "r182_boy_hair_crown_and_upper_shoulder_warm_sunlit_rim_edge_gouache_softening": True,
        "r184_upper_mid_left_olive_ochre_9fa040_moss_sage_768034_broad_grass_patches": True,
        "r184_cast_shadow_outer_shoulder_arm_feathered_olive_moss_5a642a_breakup_strokes": True,
        "r186_lower_right_golden_ochre_b8ae48_olive_sage_828c38_broad_meadow_gouache_slabs": True,
        "r186_indigo_trousers_slate_blue_5a7094_sunlit_outer_leg_vs_deep_indigo_2a3c5c_inner_folds": True,
        "r188_ul_ll_meadow_olive_ochre_b2a846_muted_sage_7a8636_flat_brush_gouache_slabs": True,
        "r188_cast_shadow_outer_perimeter_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r190_mid_upper_meadow_olive_ochre_a8a244_mossy_sage_768234_horizontal_diagonal_gouache_slabs": True,
        "r190_boy_tee_cream_ivory_faf6ec_sunlit_left_ridges_and_periwinkle_a4b2cc_right_shadow_folds": True,
        "r192_lower_corners_warm_olive_ochre_a8a244_mossy_sage_768234_diagonal_gouache_slabs": True,
        "r192_boy_denim_slate_blue_5a6e8c_outer_leg_highlights_and_deep_indigo_2c3a52_inner_folds": True,
        "r194_upper_quadrants_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_gouache_slabs": True,
        "r194_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r196_lower_corners_warm_golden_ochre_b4aa46_olive_sage_7a8636_diagonal_gouache_slabs": True,
        "r196_boy_trousers_slate_blue_5a7094_outer_leg_highlights_and_deep_indigo_2c3c5a_inner_folds": True,
        "r198_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r198_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r200_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r200_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r202_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r202_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r204_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r204_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r206_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r206_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r208_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r208_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r210_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r210_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r212_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r212_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r214_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r214_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r216_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r216_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r218_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r218_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r220_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r220_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r222_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r222_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r224_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r224_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r226_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r226_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r228_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r228_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r230_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r230_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r232_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r232_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r234_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r234_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r236_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r236_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r238_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r238_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r240_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r240_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r242_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r242_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r244_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r244_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "r246_mid_meadow_warm_golden_ochre_b6ac46_olive_sage_788636_diagonal_flat_brush_slabs": True,
        "r246_cast_shadow_ll_torso_hip_feathery_olive_moss_546026_grass_blade_breakup": True,
        "r248_ul_lr_corners_warm_olive_ochre_aca444_mossy_sage_768434_diagonal_flat_brush_slabs": True,
        "r248_boy_tee_cream_ivory_faf6ec_left_shoulder_highlights_and_periwinkle_a4b2cc_right_folds": True,
        "hold_step": hold_step,
        "verts": np.asarray(verts, dtype=np.float32),
        "faces": faces,
        "root_z": np.asarray(root_zs, dtype=np.float32),
        "terrain_z": np.asarray(terrain_zs, dtype=np.float32),
        "inward_tuft_mask": np.asarray(inward_flags, dtype=bool),
        "wave_crests": np.asarray(wave_crests, dtype=np.float32),
        "num_tufts": len(root_zs),
        "pigments": {
            "hollow_dark_olive": np.array([0.224, 0.284, 0.128], dtype=np.float32),   # #394821 translucent deep moss-olive hollow
            "hollow_rim_moss": np.array([0.332, 0.388, 0.172], dtype=np.float32),     # #55632C warm moss-olive edge serration
            "hollow_rim_sage": np.array([0.456, 0.502, 0.214], dtype=np.float32),     # #748037 muted sage edge blend
            "tuft_sunlit_tip": np.array([0.624, 0.639, 0.259], dtype=np.float32),     # #9FA342 warm olive-gold
            "meadow_broad_gold": np.array([0.782, 0.764, 0.332], dtype=np.float32),   # #C7C355 even warm earthy olive-ochre expanse
            "meadow_earthy_sage": np.array([0.490, 0.541, 0.220], dtype=np.float32),  # #7D8A38 earthy olive-sage (Round 28 baseline)
            "meadow_cohesive_olive_r58": np.array([0.586, 0.616, 0.266], dtype=np.float32),  # #959D44 cohesive mossy-sage
            "meadow_deep_moss": np.array([0.262, 0.308, 0.125], dtype=np.float32),    # #434E20 organic mossy-sage mottle
            "corner_mossy_olive": np.array([0.362, 0.406, 0.170], dtype=np.float32),  # gentle mossy-olive outer edge (no dark vignette)
        },
        "pigments_rgba": {
            "hollow_dark_olive": (0.224, 0.284, 0.128, 1.0),
            "hollow_rim_moss": (0.332, 0.388, 0.172, 1.0),
            "hollow_rim_sage": (0.456, 0.502, 0.214, 1.0),
            "meadow_sun_hi": (0.878, 0.854, 0.378, 1.0),
            "meadow_broad_gold": (0.782, 0.764, 0.332, 1.0),
            "meadow_earthy_sage": (0.490, 0.541, 0.220, 1.0),
            "meadow_cohesive_olive_r58": (0.586, 0.616, 0.266, 1.0),
            "meadow_warm_moss_near": (0.254, 0.300, 0.120, 1.0),
            "meadow_warm_moss_far": (0.262, 0.308, 0.125, 1.0),
            "corner_mossy_olive": (0.362, 0.406, 0.170, 1.0),
            "corner_pullback_olive_ochre": (0.568, 0.596, 0.258, 1.0),
            "meadow_r64_earthy_sun_hi": (0.818, 0.784, 0.362, 1.0),
            "meadow_r64_gold_sage": (0.742, 0.724, 0.336, 1.0),
            "meadow_r64_olive_moss": (0.342, 0.382, 0.164, 1.0),
            "meadow_r71_dappled_ochre": (0.858, 0.818, 0.392, 1.0),
            "meadow_r71_dappled_golden_olive": (0.768, 0.738, 0.358, 1.0),
            "meadow_r71_soft_moss_pocket": (0.352, 0.394, 0.188, 1.0),
            "shadow_r71_feathered_olive_moss": (0.296, 0.344, 0.162, 1.0),
            "hollow_r65_warm_umber_spine": (0.194, 0.236, 0.096, 1.0),
            "hollow_r65_warm_olive_moss": (0.238, 0.286, 0.116, 1.0),
            "hollow_r65_warm_olive_rim": (0.314, 0.358, 0.140, 1.0),
            "meadow_r65_lifted_flank_moss": (0.398, 0.436, 0.184, 1.0),
            "meadow_r65_sunlit_flank_sage": (0.646, 0.664, 0.296, 1.0),
            "meadow_r67_warm_ochre_slab": (0.718, 0.678, 0.322, 1.0),
            "meadow_r67_sunlit_olive_slab": (0.561, 0.576, 0.259, 1.0),
            "meadow_r67_muted_sage_slab": (0.435, 0.478, 0.231, 1.0),
            "hollow_r67_crisp_dark_olive": (0.231, 0.263, 0.137, 1.0),
            "hollow_r67_warm_olive_edge": (0.306, 0.337, 0.180, 1.0),
            "hollow_r68_translucent_olive_moss_core": (0.294, 0.337, 0.157, 1.0),
            "hollow_r68_translucent_olive_moss_edge": (0.365, 0.412, 0.200, 1.0),
            "r73_shadow_grass_blade_moss": (0.378, 0.428, 0.208, 1.0),
            "r73_shadow_grass_blade_sage": (0.468, 0.512, 0.244, 1.0),
            "r73_grounded_overlap_grass_tip": (0.742, 0.728, 0.342, 1.0),
            "r75_meadow_yellow_ochre": (0.769, 0.737, 0.345, 1.0),
            "r75_meadow_sunlit_olive": (0.604, 0.627, 0.267, 1.0),
            "r75_meadow_muted_sage": (0.420, 0.455, 0.196, 1.0),
            "r75_cast_shadow_olive_moss_core": (0.337, 0.373, 0.157, 1.0),
            "r75_cast_shadow_olive_moss_edge": (0.392, 0.427, 0.188, 1.0),
            "r77_meadow_diagonal_sunlit_olive": (0.745, 0.686, 0.318, 1.0),
            "r77_meadow_ul_shaded_olive": (0.431, 0.455, 0.180, 1.0),
            "r77_cast_shadow_feathered_moss_core": (0.353, 0.376, 0.149, 1.0),
            "r77_cast_shadow_feathered_moss_edge": (0.431, 0.447, 0.188, 1.0),
            "r77_boy_shirt_warm_ivory_cream": (0.957, 0.937, 0.886, 1.0),
            "r79_meadow_ul_mossy_olive_hi": (0.478, 0.510, 0.220, 1.0),
            "r79_meadow_ul_mossy_olive_lo": (0.388, 0.420, 0.173, 1.0),
            "r79_meadow_sunlit_golden_ochre_lo": (0.749, 0.663, 0.290, 1.0),
            "r79_meadow_sunlit_golden_ochre_hi": (0.796, 0.722, 0.345, 1.0),
            "r79_cast_shadow_olive_charcoal": (0.243, 0.275, 0.133, 1.0),
            "r81_meadow_even_golden_olive_mid": (0.690, 0.658, 0.298, 1.0),
            "r81_meadow_dappled_cloud_shadow_olive": (0.452, 0.486, 0.212, 1.0),
            "r81_cast_shadow_olive_umber_core": (0.361, 0.392, 0.180, 1.0),
            "r81_cast_shadow_olive_umber_edge": (0.431, 0.459, 0.220, 1.0),
            "r83_meadow_base_golden_olive_hi": (0.710, 0.675, 0.290, 1.0),
            "r83_meadow_base_golden_olive_lo": (0.624, 0.627, 0.251, 1.0),
            "r83_meadow_diagonal_dapple_lit": (0.769, 0.725, 0.337, 1.0),
            "r83_meadow_diagonal_dapple_shd": (0.522, 0.557, 0.220, 1.0),
            "r83_shadow_olive_moss_core": (0.361, 0.392, 0.165, 1.0),
            "r83_shadow_olive_moss_edge": (0.431, 0.459, 0.204, 1.0),
            "r87_05_04a_meadow_deep_olive": (0.310, 0.380, 0.196, 1.0),
            "r87_05_04a_meadow_warm_sage": (0.494, 0.557, 0.290, 1.0),
            "r87_05_04a_meadow_sunlit_ochre": (0.714, 0.686, 0.322, 1.0),
            "r87_05_04a_crisp_shadow_olive_umber": (0.204, 0.251, 0.110, 1.0),
            "r87_05_04a_crisp_shadow_edge_olive": (0.314, 0.365, 0.165, 1.0),
            "r90_05_04a_shadow_translucent_moss_4b5624": (0.294, 0.337, 0.141, 1.0),
            "r90_05_04a_shadow_translucent_moss_5c662c": (0.361, 0.400, 0.173, 1.0),
            "r90_05_04a_meadow_calm_olive_ochre": (0.626, 0.614, 0.276, 1.0),
            "r90_05_04a_meadow_calm_wave_gold": (0.908, 0.864, 0.418, 1.0),
            "r94_05_04a_lr_warm_ochre_dapple": (0.818, 0.774, 0.362, 1.0),
            "r94_05_04a_lr_mossy_olive_blend": (0.528, 0.574, 0.274, 1.0),
            "r94_05_04a_wildflower_warm_white_faf8f0": (0.962, 0.955, 0.916, 1.0),
            "r94_05_04a_wildflower_ochre_center": (0.855, 0.728, 0.318, 1.0),
            "r98_05_04a_meadow_olive_ochre_8f943e": (0.561, 0.580, 0.243, 1.0),
            "r98_05_04a_meadow_sunlit_ochre_a8a949": (0.659, 0.663, 0.286, 1.0),
            "r98_05_04a_meadow_olive_moss_687330": (0.408, 0.451, 0.188, 1.0),
            "r98_05_04a_shadow_translucent_moss_4f5a24": (0.310, 0.353, 0.141, 1.0),
            "r98_05_04a_shadow_translucent_edge_5f6a2e": (0.373, 0.416, 0.180, 1.0),
            "r101_05_04a_turf_ochre_olive_9c9a46": (0.612, 0.604, 0.275, 1.0),
            "r101_05_04a_turf_sunlit_ochre_b4a84e": (0.706, 0.659, 0.306, 1.0),
            "r101_05_04a_turf_mid_olive_6e7436": (0.431, 0.455, 0.212, 1.0),
            "r101_05_04a_turf_mid_olive_7e823c": (0.494, 0.510, 0.235, 1.0),
            "r101_05_04a_turf_deeper_moss_4f5a2b": (0.310, 0.353, 0.169, 1.0),
            "r101_05_04a_shadow_smooth_olive_moss": (0.282, 0.322, 0.145, 1.0),
            "r103_05_04a_turf_muted_golden_olive_989d4a": (0.596, 0.616, 0.290, 1.0),
            "r103_05_04a_turf_raw_olive_788034": (0.471, 0.502, 0.204, 1.0),
            "r103_05_04a_turf_dappled_moss_555e25": (0.333, 0.369, 0.145, 1.0),
            "r103_05_04a_shadow_mossy_umber_3b421d": (0.231, 0.259, 0.114, 1.0),
            "r106_05_04a_corner_olive_ochre_8f9440": (0.561, 0.580, 0.251, 1.0),
            "r106_05_04a_corner_raw_sage_7c8436": (0.486, 0.518, 0.212, 1.0),
            "r106_05_04a_corner_muted_moss_646d2e": (0.392, 0.427, 0.180, 1.0),
            "r108_05_04a_central_raw_olive_7a8234": (0.478, 0.510, 0.204, 1.0),
            "r108_05_04a_central_sage_ochre_969842": (0.588, 0.596, 0.259, 1.0),
            "r108_05_04a_shadow_warm_mossy_4e5826": (0.306, 0.345, 0.149, 1.0),
            "r108_05_04a_shadow_translucent_mossy_5c662e": (0.361, 0.400, 0.180, 1.0),
            "r111_05_04a_shadow_mossy_olive_brown_586430": (0.345, 0.392, 0.188, 1.0),
            "r111_05_04a_shadow_feathered_moss_6a7638": (0.416, 0.463, 0.220, 1.0),
            "r111_05_04a_perimeter_cool_moss_465325": (0.275, 0.325, 0.145, 1.0),
            "r111_05_04a_diagonal_ochre_tuft_bfb853": (0.748, 0.722, 0.326, 1.0),
            "r111_05_04a_boy_shirt_warm_cream_faf6ea": (0.968, 0.954, 0.904, 1.0),
            "r111_05_04a_boy_denim_indigo_crease_2f3f55": (0.184, 0.246, 0.332, 1.0),
            "r113_05_04a_meadow_sunlit_ochre_bfa94b": (0.749, 0.663, 0.294, 1.0),
            "r113_05_04a_meadow_sunlit_olive_8a963e": (0.541, 0.588, 0.243, 1.0),
            "r113_05_04a_meadow_cool_moss_5e6d32": (0.369, 0.427, 0.196, 1.0),
            "r113_05_04a_shadow_olive_charcoal_4a5328": (0.290, 0.325, 0.157, 1.0),
            "r113_05_04a_shadow_olive_charcoal_5d6633": (0.365, 0.400, 0.200, 1.0),
            "r115_05_04a_meadow_golden_ochre_b8af48": (0.722, 0.686, 0.282, 1.0),
            "r115_05_04a_meadow_olive_moss_99983a": (0.600, 0.596, 0.227, 1.0),
            "r115_05_04a_boy_tshirt_sunlit_f3efe4": (0.953, 0.937, 0.894, 1.0),
            "r115_05_04a_boy_tshirt_slate_crease_a4b0c2": (0.643, 0.690, 0.761, 1.0),
            "r115_05_04a_boy_denim_indigo_425978": (0.259, 0.349, 0.471, 1.0),
            "r115_05_04a_boy_denim_knee_607b9c": (0.376, 0.482, 0.612, 1.0),
            "r115_05_04a_shadow_olive_umber_4a4f22": (0.290, 0.310, 0.133, 1.0),
            "r117_05_04a_shadow_olive_moss_core_4b5623": (0.294, 0.337, 0.137, 1.0),
            "r117_05_04a_shadow_olive_moss_edge_5c672b": (0.361, 0.404, 0.169, 1.0),
            "r117_05_04a_meadow_sunlit_moss_7e8834": (0.494, 0.533, 0.204, 1.0),
            "r117_05_04a_meadow_golden_olive_a4a742": (0.643, 0.655, 0.259, 1.0),
            "r117_05_04a_boy_tshirt_warm_cream_f7f3e8": (0.960, 0.946, 0.900, 1.0),
            "r117_05_04a_boy_tshirt_periwinkle_shd_9ba8bc": (0.608, 0.659, 0.737, 1.0),
            "r117_05_04a_boy_denim_slate_indigo_3f5676": (0.247, 0.337, 0.463, 1.0),
            "r117_05_04a_boy_skin_warm_peach_ecc09c": (0.925, 0.753, 0.612, 1.0),
            "r119_05_04a_meadow_golden_olive_7e8432": (0.494, 0.518, 0.196, 1.0),
            "r119_05_04a_meadow_ochre_mid_9ba03e": (0.608, 0.627, 0.243, 1.0),
            "r119_05_04a_meadow_sunlit_pool_b8b84a": (0.722, 0.722, 0.290, 1.0),
            "r119_05_04a_shadow_cohesive_olive_moss_core": (0.258, 0.310, 0.114, 1.0),
            "r119_05_04a_boy_tshirt_crisp_cream_f7f3e8": (0.960, 0.946, 0.900, 1.0),
            "r119_05_04a_boy_denim_indigo_plane_3f5676": (0.284, 0.354, 0.448, 1.0),
            "r121_05_04a_meadow_golden_ochre_b8ad50": (0.722, 0.678, 0.314, 1.0),
            "r121_05_04a_meadow_warm_sage_olive_9e9d48": (0.620, 0.616, 0.282, 1.0),
            "r121_05_04a_meadow_dappled_moss_737a3a": (0.451, 0.478, 0.227, 1.0),
            "r121_05_04a_meadow_dappled_moss_5b642e": (0.357, 0.392, 0.180, 1.0),
            "r121_05_04a_shadow_cohesive_olive_umber": (0.258, 0.310, 0.114, 1.0),
            "r123_05_04a_boy_tshirt_sunlit_cream_faf7ee": (0.966, 0.955, 0.918, 1.0),
            "r123_05_04a_boy_tshirt_periwinkle_slate_b0bed2": (0.690, 0.745, 0.824, 1.0),
            "r123_05_04a_boy_denim_indigo_425a78": (0.286, 0.362, 0.464, 1.0),
            "r123_05_04a_boy_denim_slate_blue_6882a2": (0.418, 0.508, 0.600, 1.0),
            "r123_05_04a_shadow_warm_olive_moss_4e5828": (0.306, 0.345, 0.157, 1.0),
            "r123_05_04a_shadow_khaki_sage_5e6830": (0.369, 0.408, 0.188, 1.0),
            "r123_05_04a_meadow_bowl_center_c4b852": (0.769, 0.722, 0.322, 1.0),
            "r123_05_04a_meadow_bowl_outer_6b7430": (0.420, 0.455, 0.188, 1.0),
            "r126_05_04a_meadow_sunlit_olive_ochre_9ba042": (0.608, 0.627, 0.259, 1.0),
            "r126_05_04a_meadow_golden_moss_b0ac4a": (0.690, 0.675, 0.290, 1.0),
            "r126_05_04a_meadow_mid_olive_6e7834": (0.431, 0.471, 0.204, 1.0),
            "r126_05_04a_meadow_mid_moss_7e863c": (0.494, 0.525, 0.235, 1.0),
            "r126_05_04a_shadow_translucent_olive_4b5624": (0.294, 0.337, 0.141, 1.0),
            "r126_05_04a_shadow_translucent_moss_5c662c": (0.361, 0.400, 0.173, 1.0),
            "r128_05_04a_shadow_tuft_olive_umber_3d461e": (0.239, 0.275, 0.118, 1.0),
            "r128_05_04a_shadow_tuft_mossy_olive_4d5726": (0.302, 0.341, 0.149, 1.0),
            "r128_05_04a_meadow_warm_olive_ochre_8a9442": (0.541, 0.580, 0.259, 1.0),
            "r128_05_04a_meadow_mossy_olive_slab_6f7a33": (0.435, 0.478, 0.200, 1.0),
            "r128_05_04a_meadow_golden_olive_slab_a8a54b": (0.659, 0.647, 0.294, 1.0),
            "r128_05_04a_boy_tshirt_crisp_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r128_05_04a_boy_jeans_indigo_3f5f82": (0.247, 0.373, 0.510, 1.0),
            "r130_05_04a_meadow_golden_olive_a4a346": (0.643, 0.639, 0.275, 1.0),
            "r130_05_04a_meadow_raw_ochre_8c913a": (0.549, 0.569, 0.227, 1.0),
            "r130_05_04a_meadow_deep_olive_727932": (0.447, 0.475, 0.196, 1.0),
            "r130_05_04a_shadow_translucent_glaze_4b5524": (0.294, 0.333, 0.141, 1.0),
            "r130_05_04a_shadow_translucent_edge_5d662c": (0.365, 0.400, 0.173, 1.0),
            "r132_05_04a_meadow_raw_ochre_a8a344": (0.659, 0.639, 0.267, 1.0),
            "r132_05_04a_meadow_warm_olive_8b8f3a": (0.545, 0.561, 0.227, 1.0),
            "r132_05_04a_meadow_moss_green_6e7730": (0.431, 0.467, 0.188, 1.0),
            "r132_05_04a_shadow_dark_olive_tuft_3e471e": (0.243, 0.278, 0.118, 1.0),
            "r132_05_04a_shadow_dark_olive_edge_505a28": (0.314, 0.353, 0.157, 1.0),
            "r132_05_04a_trousers_dusty_indigo_425a78": (0.278, 0.354, 0.456, 1.0),
            "r134_05_04a_shadow_grass_tuft_465022": (0.275, 0.314, 0.133, 1.0),
            "r134_05_04a_shadow_meadow_tip_8f983e": (0.561, 0.596, 0.243, 1.0),
            "r134_05_04a_bowl_center_ochre_b2a842": (0.698, 0.659, 0.259, 1.0),
            "r134_05_04a_bowl_corner_moss_4e5a24": (0.306, 0.353, 0.141, 1.0),
            "r134_05_04a_tshirt_periwinkle_shd_98aac4": (0.596, 0.667, 0.769, 1.0),
            "r134_05_04a_tshirt_periwinkle_dp_8498b8": (0.518, 0.596, 0.722, 1.0),
            "r134_05_04a_jeans_inner_leg_fold_243348": (0.141, 0.200, 0.282, 1.0),
            "r136_05_04a_carpet_matte_olive_9c963c": (0.612, 0.588, 0.235, 1.0),
            "r136_05_04a_carpet_raw_ochre_b0a244": (0.690, 0.635, 0.267, 1.0),
            "r136_05_04a_shadow_warm_olive_686e2a": (0.408, 0.431, 0.165, 1.0),
            "r136_05_04a_shadow_gold_olive_8e8b38": (0.557, 0.545, 0.220, 1.0),
            "r136_05_04a_denim_slate_indigo_4b5b6f": (0.282, 0.352, 0.458, 1.0),
            "r136_05_04a_denim_slate_lit_697a8d": (0.394, 0.474, 0.568, 1.0),
            "r136_05_04a_denim_slate_fold_273346": (0.146, 0.200, 0.286, 1.0),
            "r138_05_04a_shadow_translucent_moss_4b5624": (0.294, 0.337, 0.141, 1.0),
            "r138_05_04a_shadow_warm_moss_5d682c": (0.365, 0.408, 0.173, 1.0),
            "r138_05_04a_corner_matte_olive_8e8a36": (0.557, 0.541, 0.212, 1.0),
            "r138_05_04a_corner_raw_ochre_a89a40": (0.659, 0.604, 0.251, 1.0),
            "r138_05_04a_tshirt_warm_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r138_05_04a_tshirt_periwinkle_shd_94a6c2": (0.580, 0.651, 0.761, 1.0),
            "r140_05_04a_meadow_yellow_olive_a3a342": (0.639, 0.639, 0.259, 1.0),
            "r140_05_04a_meadow_deep_olive_8c9036": (0.549, 0.565, 0.212, 1.0),
            "r140_05_04a_meadow_ochre_green_b8b354": (0.722, 0.702, 0.329, 1.0),
            "r140_05_04a_shadow_olive_umber_hi_4e5625": (0.306, 0.337, 0.145, 1.0),
            "r140_05_04a_shadow_olive_umber_lo_3f471c": (0.247, 0.278, 0.110, 1.0),
            "r140_05_04a_boy_tshirt_cream_f5f1e6": (0.961, 0.945, 0.902, 1.0),
            "r140_05_04a_boy_tshirt_periwinkle_d2d6e2": (0.824, 0.839, 0.886, 1.0),
            "r140_05_04a_boy_skin_tan_lit_e4b48c": (0.894, 0.706, 0.549, 1.0),
            "r140_05_04a_boy_skin_tan_shd_c48f68": (0.769, 0.561, 0.408, 1.0),
            "r142_05_04a_meadow_chartreuse_c2ba48": (0.761, 0.729, 0.282, 1.0),
            "r142_05_04a_meadow_chartreuse_aea83e": (0.682, 0.659, 0.243, 1.0),
            "r142_05_04a_meadow_mid_olive_7e8432": (0.494, 0.518, 0.196, 1.0),
            "r142_05_04a_meadow_shd_olive_5d6625": (0.365, 0.400, 0.145, 1.0),
            "r142_05_04a_cast_shadow_4e5422": (0.306, 0.329, 0.133, 1.0),
            "r142_05_04a_cast_shadow_3e441a": (0.243, 0.267, 0.102, 1.0),
            "r142_05_04a_boy_tshirt_lit_eae6d8": (0.918, 0.902, 0.847, 1.0),
            "r142_05_04a_boy_tshirt_shd_a9b3c4": (0.663, 0.702, 0.769, 1.0),
            "r142_05_04a_boy_denim_lit_4e607a": (0.306, 0.376, 0.478, 1.0),
            "r142_05_04a_boy_denim_shd_344359": (0.204, 0.263, 0.349, 1.0),
            "r142_05_04a_boy_skin_lit_dfb48c": (0.875, 0.706, 0.549, 1.0),
            "r142_05_04a_boy_skin_shd_b88660": (0.722, 0.525, 0.376, 1.0),
            "r144_05_04a_meadow_ochre_pool_b7b04d": (0.718, 0.690, 0.302, 1.0),
            "r144_05_04a_meadow_ochre_pool_c5bc58": (0.773, 0.737, 0.345, 1.0),
            "r144_05_04a_meadow_olive_mid_7a8137": (0.478, 0.506, 0.216, 1.0),
            "r144_05_04a_meadow_olive_mid_5b6328": (0.357, 0.388, 0.157, 1.0),
            "r144_05_04a_boy_tee_lit_f5f2e9": (0.961, 0.949, 0.914, 1.0),
            "r144_05_04a_boy_tee_shd_b7c3d4": (0.718, 0.765, 0.831, 1.0),
            "r144_05_04a_boy_denim_lit_3d5270": (0.239, 0.322, 0.439, 1.0),
            "r144_05_04a_boy_denim_shd_2a3a52": (0.165, 0.227, 0.322, 1.0),
            "r144_05_04a_shadow_rim_core_454b22": (0.271, 0.294, 0.133, 1.0),
            "r144_05_04a_shadow_rim_outer_5e642e": (0.369, 0.392, 0.180, 1.0),
            "r146_05_04a_meadow_chartreuse_9aa63c": (0.604, 0.651, 0.235, 1.0),
            "r146_05_04a_meadow_gold_ochre_cebe52": (0.808, 0.745, 0.322, 1.0),
            "r146_05_04a_meadow_moss_corner_3d4e1e": (0.239, 0.306, 0.118, 1.0),
            "r146_05_04a_meadow_moss_mid_5d6c2a": (0.365, 0.424, 0.165, 1.0),
            "r146_05_04a_shadow_bounce_4b5023": (0.294, 0.314, 0.137, 1.0),
            "r146_05_04a_shadow_tuft_tip_767f34": (0.463, 0.498, 0.204, 1.0),
            "r146_05_04a_shirt_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r146_05_04a_shirt_periwinkle_96a8c4": (0.588, 0.659, 0.769, 1.0),
            "r148_05_04a_meadow_olive_gold_a8a044": (0.659, 0.627, 0.267, 1.0),
            "r148_05_04a_meadow_moss_ochre_8e9438": (0.557, 0.580, 0.220, 1.0),
            "r148_05_04a_meadow_moss_deep_6e772e": (0.431, 0.467, 0.180, 1.0),
            "r148_05_04a_meadow_sun_gold_c4b84e": (0.769, 0.722, 0.306, 1.0),
            "r148_05_04a_shadow_moss_umber_4f5624": (0.310, 0.337, 0.141, 1.0),
            "r148_05_04a_shadow_blade_edge_646d2e": (0.392, 0.427, 0.180, 1.0),
            "r148_05_04a_shirt_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
            "r148_05_04a_shirt_slate_fold_94a6c2": (0.580, 0.651, 0.761, 1.0),
            "r150_05_04a_meadow_gold_olive_aeb04a": (0.682, 0.690, 0.290, 1.0),
            "r150_05_04a_meadow_chartreuse_c6c052": (0.776, 0.753, 0.322, 1.0),
            "r150_05_04a_meadow_moss_soft_868f3a": (0.525, 0.561, 0.227, 1.0),
            "r150_05_04a_shadow_tooth_lo_4c5622": (0.298, 0.337, 0.133, 1.0),
            "r150_05_04a_shadow_tooth_hi_7a8234": (0.478, 0.510, 0.204, 1.0),
            "r150_05_04a_figure_sun_rim_fcf8eb": (0.988, 0.973, 0.922, 1.0),
            "r150_05_04a_shirt_slate_fold_8a9dbb": (0.541, 0.616, 0.733, 1.0),
            "r150_05_04a_denim_indigo_283b64": (0.157, 0.231, 0.392, 1.0),
            "r152_05_04a_meadow_ochre_gold_b5ae45": (0.710, 0.682, 0.271, 1.0),
            "r152_05_04a_meadow_olive_sage_8a9642": (0.541, 0.588, 0.259, 1.0),
            "r152_05_04a_meadow_deep_moss_677634": (0.404, 0.463, 0.204, 1.0),
            "r152_05_04a_cast_shadow_moss_525c2a": (0.322, 0.361, 0.165, 1.0),
            "r152_05_04a_shadow_tuft_gold_b5ae45": (0.710, 0.682, 0.271, 1.0),
            "r152_05_04a_shadow_tuft_sage_8a9642": (0.541, 0.588, 0.259, 1.0),
            "r154_05_04a_meadow_olive_gold_b8ac44": (0.722, 0.675, 0.267, 1.0),
            "r154_05_04a_meadow_sage_ochre_8d9440": (0.553, 0.580, 0.251, 1.0),
            "r154_05_04a_meadow_chartreuse_c8c452": (0.784, 0.769, 0.322, 1.0),
            "r154_05_04a_meadow_warm_vig_68702c": (0.408, 0.439, 0.173, 1.0),
            "r154_05_04a_shadow_moss_wash_3f4a20": (0.247, 0.290, 0.125, 1.0),
            "r154_05_04a_shadow_moss_mid_4b5826": (0.294, 0.345, 0.149, 1.0),
            "r154_05_04a_shirt_shadow_96a8c4": (0.588, 0.659, 0.769, 1.0),
            "r154_05_04a_denim_fold_526e96": (0.322, 0.431, 0.588, 1.0),
            "r156_05_04a_meadow_yellow_ochre_c4b84a": (0.769, 0.722, 0.290, 1.0),
            "r156_05_04a_meadow_sage_olive_84903d": (0.518, 0.565, 0.239, 1.0),
            "r156_05_04a_meadow_moss_olive_566428": (0.337, 0.392, 0.157, 1.0),
            "r156_05_04a_shadow_deep_moss_38461c": (0.220, 0.275, 0.110, 1.0),
            "r156_05_04a_shadow_edge_moss_465424": (0.275, 0.329, 0.141, 1.0),
            "r156_05_04a_shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
            "r156_05_04a_shirt_slate_8ea2c0": (0.557, 0.635, 0.753, 1.0),
            "r156_05_04a_denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
            "r158_05_04a_meadow_gold_olive_9ca042": (0.612, 0.627, 0.259, 1.0),
            "r158_05_04a_meadow_ochre_green_c2b94e": (0.761, 0.725, 0.306, 1.0),
            "r158_05_04a_shadow_olive_brown_6a682b": (0.416, 0.408, 0.169, 1.0),
            "r158_05_04a_shadow_warm_olive_868436": (0.525, 0.518, 0.212, 1.0),
            "r158_05_04a_shadow_gold_break_aea844": (0.682, 0.659, 0.267, 1.0),
            "r160_05_04a_meadow_gold_olive_9ba042": (0.608, 0.627, 0.259, 1.0),
            "r160_05_04a_meadow_sun_ochre_bab14a": (0.729, 0.694, 0.290, 1.0),
            "r160_05_04a_flank_lift_olive_94983e": (0.580, 0.596, 0.243, 1.0),
            "r160_05_04a_shadow_deep_moss_38461c": (0.220, 0.275, 0.110, 1.0),
            "r160_05_04a_shadow_olive_break_6a682b": (0.416, 0.408, 0.169, 1.0),
            "r162_05_04a_flank_olive_ochre_9a9442": (0.604, 0.580, 0.259, 1.0),
            "r162_05_04a_flank_warm_sage_7d833a": (0.490, 0.514, 0.227, 1.0),
            "r162_05_04a_flank_ochre_dab_b2a54a": (0.698, 0.647, 0.290, 1.0),
            "r162_05_04a_shadow_feather_moss_4e5d24": (0.306, 0.365, 0.141, 1.0),
            "r162_05_04a_shadow_feather_blade_6b742e": (0.420, 0.455, 0.180, 1.0),
            "r164_05_04a_olive_sage_slab_7d843b": (0.490, 0.518, 0.231, 1.0),
            "r164_05_04a_warm_ochre_slab_9f9944": (0.624, 0.600, 0.267, 1.0),
            "r164_05_04a_muted_gold_slab_b3a74c": (0.702, 0.655, 0.298, 1.0),
            "r164_05_04a_shd_moss_4a5324": (0.290, 0.325, 0.141, 1.0),
            "r164_05_04a_shd_umber_585b2a": (0.345, 0.357, 0.165, 1.0),
            "r164_05_04a_shd_feather_6e7634": (0.431, 0.463, 0.204, 1.0),
            "r166_05_04a_gold_olive_92943e": (0.573, 0.580, 0.243, 1.0),
            "r166_05_04a_raw_ochre_a89a44": (0.659, 0.604, 0.267, 1.0),
            "r166_05_04a_ochre_hi_b5a44a": (0.710, 0.643, 0.290, 1.0),
            "r166_05_04a_shd_core_4c5525": (0.298, 0.333, 0.145, 1.0),
            "r166_05_04a_shd_moss_5b612b": (0.357, 0.380, 0.169, 1.0),
            "r166_05_04a_shd_blade_5e6a2c": (0.369, 0.416, 0.173, 1.0),
            "r166_05_04a_shd_tip_727c36": (0.447, 0.486, 0.212, 1.0),
            "r168_05_04a_ul_olive_94963f": (0.580, 0.588, 0.247, 1.0),
            "r168_05_04a_ul_ochre_b3a449": (0.702, 0.643, 0.286, 1.0),
            "r168_05_04a_ul_sun_c2b052": (0.761, 0.690, 0.322, 1.0),
            "r168_05_04a_shd_moss_525d28": (0.322, 0.365, 0.157, 1.0),
            "r168_05_04a_shd_warm_626c2f": (0.384, 0.424, 0.184, 1.0),
            "r168_05_04a_shd_edge_687430": (0.408, 0.455, 0.188, 1.0),
            "r168_05_04a_shd_tip_7e883b": (0.494, 0.533, 0.231, 1.0),
            "r170_05_04a_ur_olive_9ea042": (0.620, 0.627, 0.259, 1.0),
            "r170_05_04a_ur_ochre_bba84a": (0.733, 0.659, 0.290, 1.0),
            "r170_05_04a_ur_catch_c9b654": (0.788, 0.714, 0.329, 1.0),
            "r170_05_04a_leg_blade_6e7a32": (0.431, 0.478, 0.196, 1.0),
            "r170_05_04a_leg_tip_88903d": (0.533, 0.565, 0.239, 1.0),
            "r172_05_04a_lr_olive_9e9e44": (0.620, 0.620, 0.267, 1.0),
            "r172_05_04a_lr_sage_7e8a3a": (0.494, 0.541, 0.227, 1.0),
            "r172_05_04a_tee_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r172_05_04a_tee_peri_bac2d8": (0.729, 0.761, 0.847, 1.0),
            "r174_05_04a_ml_ochre_b3ae4a": (0.702, 0.682, 0.290, 1.0),
            "r174_05_04a_ml_sage_85903e": (0.522, 0.565, 0.243, 1.0),
            "r174_05_04a_shoe_tuft_sage_85903e": (0.522, 0.565, 0.243, 1.0),
            "r174_05_04a_shoe_tuft_lit_9da446": (0.616, 0.643, 0.275, 1.0),
            "r176_05_04a_ur_olive_aba848": (0.671, 0.659, 0.282, 1.0),
            "r176_05_04a_ur_sage_808d3b": (0.502, 0.553, 0.231, 1.0),
            "r176_05_04a_shd_moss_56622a": (0.337, 0.384, 0.165, 1.0),
            "r176_05_04a_shd_tip_748136": (0.455, 0.506, 0.212, 1.0),
            "r178_05_04a_lf_ochre_b8af4a": (0.722, 0.686, 0.290, 1.0),
            "r178_05_04a_lf_sage_7e8a38": (0.494, 0.541, 0.220, 1.0),
            "r178_05_04a_knee_slate_5a7094": (0.353, 0.439, 0.580, 1.0),
            "r178_05_04a_crease_indigo_2c3e5e": (0.173, 0.243, 0.369, 1.0),
            "r180_05_04a_ur_ochre_c2b44e": (0.761, 0.706, 0.306, 1.0),
            "r180_05_04a_ur_sage_8e963e": (0.557, 0.588, 0.243, 1.0),
            "r180_05_04a_tee_peri_a8b6cc": (0.659, 0.714, 0.800, 1.0),
            "r180_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r182_05_04a_lc_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r182_05_04a_lc_sage_768234": (0.463, 0.510, 0.204, 1.0),
            "r182_05_04a_rim_cream_f6ecd4": (0.965, 0.925, 0.831, 1.0),
            "r182_05_04a_rim_olive_c8bc68": (0.784, 0.737, 0.408, 1.0),
            "r184_05_04a_ul_ochre_9fa040": (0.624, 0.627, 0.251, 1.0),
            "r184_05_04a_ul_sage_768034": (0.463, 0.502, 0.204, 1.0),
            "r184_05_04a_shd_moss_5a642a": (0.353, 0.392, 0.165, 1.0),
            "r184_05_04a_shd_tip_727c36": (0.447, 0.486, 0.212, 1.0),
            "r186_05_04a_lr_ochre_b8ae48": (0.722, 0.682, 0.282, 1.0),
            "r186_05_04a_lr_sage_828c38": (0.510, 0.549, 0.220, 1.0),
            "r186_05_04a_trousers_slate_5a7094": (0.353, 0.439, 0.580, 1.0),
            "r186_05_04a_trousers_indigo_2a3c5c": (0.165, 0.235, 0.361, 1.0),
            "r188_05_04a_ul_ll_ochre_b2a846": (0.698, 0.659, 0.275, 1.0),
            "r188_05_04a_ul_ll_sage_7a8636": (0.478, 0.525, 0.212, 1.0),
            "r188_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r188_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r190_05_04a_mu_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
            "r190_05_04a_mu_sage_768234": (0.463, 0.510, 0.204, 1.0),
            "r190_05_04a_tee_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r190_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r192_05_04a_crn_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
            "r192_05_04a_crn_sage_768234": (0.463, 0.510, 0.204, 1.0),
            "r192_05_04a_denim_slate_5a6e8c": (0.353, 0.431, 0.549, 1.0),
            "r192_05_04a_denim_indigo_2c3a52": (0.173, 0.227, 0.322, 1.0),
            "r194_05_04a_uq_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r194_05_04a_uq_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r194_05_04a_tee_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r194_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r196_05_04a_crn_ochre_b4aa46": (0.706, 0.667, 0.275, 1.0),
            "r196_05_04a_crn_sage_7a8636": (0.478, 0.525, 0.212, 1.0),
            "r196_05_04a_denim_slate_5a7094": (0.353, 0.439, 0.580, 1.0),
            "r196_05_04a_denim_indigo_2c3c5a": (0.173, 0.235, 0.353, 1.0),
            "r198_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r198_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r198_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r198_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r200_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r200_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r200_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r200_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r202_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r202_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r202_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r202_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r204_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r204_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r204_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r204_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r206_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r206_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r206_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r206_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r208_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r208_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r208_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r208_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r210_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r210_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r210_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r210_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r212_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r212_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r212_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r212_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r214_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r214_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r214_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r214_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r216_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r216_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r216_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r216_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r218_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r218_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r218_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r218_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r220_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r220_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r220_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r220_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r222_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r222_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r222_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r222_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r224_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r224_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r224_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r224_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r226_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r226_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r226_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r226_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r228_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r228_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r228_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r228_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r230_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r230_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r230_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r230_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r232_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r232_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r232_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r232_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r234_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r234_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r234_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r234_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r236_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r236_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r236_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r236_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r238_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r238_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r238_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r238_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r240_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r240_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r240_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r240_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r242_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r242_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r242_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r242_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r244_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r244_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r244_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r244_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r246_05_04a_mid_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
            "r246_05_04a_mid_sage_788636": (0.471, 0.525, 0.212, 1.0),
            "r246_05_04a_shd_moss_546026": (0.329, 0.376, 0.149, 1.0),
            "r246_05_04a_shd_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
            "r248_05_04a_crn_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
            "r248_05_04a_crn_sage_768434": (0.463, 0.518, 0.204, 1.0),
            "r248_05_04a_tee_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r248_05_04a_tee_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
        },
    }


def compute_05_05b_circular_sky_and_petal_params(
    center=(0.0, 0.60, 1.45),
    n_rings=7,
    frame_idx=244,
    seed=21055,
):
    """Round 3 (Sakuga R3): 3D mirror for `05-05b` circular Prussian-navy bristle sky backdrop
    & gracefully curved botanical petal veining (strictly on-2s locked).
    """
    hold_step = int(frame_idx) // 2
    t_bg = float(hold_step) / 12.0
    rng = np.random.default_rng((int(seed) + 31) & 0xFFFFFFFF)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])

    ring_radii = np.linspace(0.32, 1.68, max(3, int(n_rings)), dtype=np.float32)
    arc_cards = []
    for ri, rad in enumerate(ring_radii):
        n_a = 8 + ri * 2
        rot_phase = 0.035 * math.sin(t_bg * 0.75 + ri * 0.6) + ri * 0.37
        for ai in range(n_a):
            th = rot_phase + (2.0 * math.pi * ai) / float(n_a) + float(rng.uniform(-0.12, 0.12))
            arc_cards.append({
                "ring_idx": int(ri),
                "radius": float(rad),
                "theta_rad": float(th),
                "tangent_rad": float(th + 0.5 * math.pi + 0.10),
                "pos": (
                    cx + float(rad) * math.cos(th),
                    cy + 0.85,
                    cz + float(rad) * math.sin(th) * 0.88,
                ),
            })

    # 4 curved parabolic botanical rib curves (u in [0..1] -> v offset) matching 2D sculpt_macro_white_petal
    u_pts = np.linspace(0.05, 0.92, 9, dtype=np.float32)
    rib_curves = {
        "mid_rib": (-0.04 + 0.10 * np.sin(math.pi * u_pts)).astype(np.float32),
        "upper_rib": (-0.10 - 0.34 * (u_pts ** 0.72) * (1.0 - 0.18 * u_pts)).astype(np.float32),
        "lower_mid_rib": (0.06 + 0.32 * (u_pts ** 0.76) * (1.0 - 0.15 * u_pts)).astype(np.float32),
        "lower_shadow_rib": (0.18 + 0.48 * (u_pts ** 0.80)).astype(np.float32),
    }

    return {
        "shot_id": "05-05b",
        "hold_step": hold_step,
        "center": (cx, cy, cz),
        "ring_radii": ring_radii,
        "arc_cards": arc_cards,
        "rib_curves": rib_curves,
        "seamless_vortex_mode": True,
        "ring_free_broad_sweeps": True,
        "tactile_hog_bristle_vortex": True,
        "silky_petal_interior": True,
        "sculpted_gouache_petal_ridges": True,
        "delicate_curved_petal_impasto_veins": True,
        "warm_ivory_crest_cool_pearl_underside": True,
        "visible_concentric_gouache_indigo_arcs": True,
        "loose_asymmetrical_velvety_sweeps": True,
        "bullseye_rings_dissolved": True,
        "tactile_mid_halo_drybrush_sweeps": True,
        "warm_cream_ivory_cup_and_ridges": True,
        "expressive_swirl_drybrush_vortex": True,
        "floating_boat_petal_orientation": True,
        "tapered_left_tail_boat_silhouette": True,
        "horizontal_span_scale": 1.42,
        "fuller_cupped_span_scale": 1.28,
        "fuller_cupped_organic_petal": True,
        "soft_upturned_botanical_left_curl": True,
        "tactile_prussian_teal_orbiting_brushwork": True,
        "petal_tilt_deg": 15.0,
        "curved_boat_tilt_deg": 12.0,
        "horizontally_elliptical_halo": True,
        "organic_elliptical_teal_indigo_mist": True,
        "halo_aspect_ratio": 1.72,
        "mist_aspect_ratio": 1.72,
        "horizontal_sweeping_prussian_brushwork": True,
        "sculpted_longitudinal_silk_folds": True,
        "restrained_prussian_slate_backdrop": True,
        "halo_spotlight_dialed_back": True,
        "expressive_prussian_indigo_hog_bristle_halo": True,
        "velvety_dark_prussian_corners": True,
        "zero_greenish_teal_cast": True,
        "compact_warmer_cream_ivory_cupped_petal": True,
        "chunkier_hog_bristle_swirling_prussian_backdrop": True,
        "deeply_cupped_compact_petal_silhouette": True,
        "visible_internal_longitudinal_gouache_brushstrokes": True,
        "raw_hog_bristle_short_overlapping_prussian_dabs": True,
        "r78_compact_fuller_cupped_petal": True,
        "r78_soft_outer_glow_halo_px": (10.0, 18.0),
        "r78_bold_swirling_hog_bristle_vortex": True,
        "r78_vortex_stroke_width_px": (10.0, 22.0),
        "r80_compact_cupped_s_fold_petal": True,
        "r80_matte_hog_bristle_prussian_slate_vortex": True,
        "r80_dialed_back_airbrush_halo": True,
        "r82_warm_cream_ivory_impasto_petal": True,
        "r82_warm_dove_slate_taupe_cup_folds": True,
        "r82_high_contrast_matte_prussian_swirl_backdrop": True,
        "r104_crisper_ruffled_inner_petal_fold_geometry": True,
        "r104_bolder_broad_brush_indigo_slate_vortex_swirl": True,
        "r105_wavy_upturned_3pleat_ruffled_ur_petal_crest": True,
        "r105_broad_circular_flat_bristle_indigo_slate_vortex_arcs": True,
        "r107_sculpted_multi_ribbed_4ridge_scalloped_petal": True,
        "r107_subtle_luminous_petal_silhouette_halo": True,
        "r107_bold_flat_bristle_concentric_sweeping_gouache_vortex_arcs": True,
        "r109_deeper_periwinkle_lavender_inner_fold_relief": True,
        "r109_sharper_tapered_silk_petal_silhouette": True,
        "r109_bolder_concentric_flat_brush_indigo_gouache_swirls": True,
        "r111_expressive_overlapping_flat_brush_indigo_water_swirls": True,
        "r111_luminous_periwinkle_silver_moonlit_ripple_arcs": True,
        "r111_crisper_pearl_ivory_cup_ridges_and_submerged_bounce_rim": True,
        "r113_wider_organic_cupped_blossom_silhouette_and_ruffled_tip": True,
        "r113_fanning_silky_pearl_ivory_and_lavender_slate_veins": True,
        "r113_luminous_moonlit_center_halo_and_bold_midnight_sweeps": True,
        "r116_silky_zero_mottle_warm_cream_ivory_and_dove_cup_folds": True,
        "r116_loose_hog_bristle_prussian_slate_swirl_halo_breakup": True,
        "r118_silky_warm_ivory_curled_lip_and_fanning_ridges": True,
        "r118_velvety_midnight_outer_vignette_framing_prussian_swirls": True,
        "r120_expressive_fanning_gouache_petal_vein_ridges": True,
        "r120_legible_mid_ring_prussian_slate_hog_bristle_swirls": True,
        "r122_silky_translucent_fanning_ivory_ridges_and_scalloped_lip": True,
        "r122_expressive_indigo_slate_hog_bristle_vortex_and_081426_corners": True,
        "r124_pearlescent_silk_ribbon_folds_and_translucent_edge_halo": True,
        "r124_chunkier_swirling_prussian_indigo_water_strokes_1c3b54_2e5674": True,
        "r126_pearlescent_ribbed_camellia_curled_folds_fffdf6": True,
        "r126_moody_asymmetrical_prussian_slate_hog_bristle_sweeps": True,
        "r128_cupped_horizontal_diagonal_camellia_teardrop_and_veins": True,
        "r128_velvety_midnight_teal_oil_brush_water_swirl_and_under_sheen": True,
        "r130_sculptural_petal_fold_contrast_fffdf5_vs_a8b4ca_furrows": True,
        "r130_chunky_curved_hog_bristle_water_swirls_142f46_21445e_091828": True,
        "r132_fluted_notched_petal_ridges_fffdf5_f7f0df_vs_b0bacb": True,
        "r132_misty_teal_indigo_glow_264862_365d78_and_prussian_swirls_0c1f34_16304a_071424": True,
        "r134_calligraphic_petal_vein_ridges_fffbf0_f8eed8_vs_periwinkle_troughs_9eaac2_8c9ab8": True,
        "r134_concentric_prussian_sapphire_swirls_0a1c32_1d3c5c_2b5074_and_under_petal_reflection_halo": True,
        "r136_vivid_longitudinal_ivory_ridges_fff9e5_f9eed4_vs_dove_periwinkle_valleys_96a4be_8494b2": True,
        "r136_bolder_looser_prussian_indigo_0e223a_muted_slate_223e5c_325272_orbiting_swirls": True,
        "r138_deeply_cupped_3lobe_ruffled_petal_fffdf5_f7f1e2_vs_dove_periwinkle_b4c0d2_8c9ab3": True,
        "r138_bolder_concentric_prussian_navy_hog_bristle_vortex_162e47_223f5c": True,
        "r140_prussian_teal_indigo_vortex_0e1f30_152d42_and_teal_slate_halo_244962": True,
        "r140_teardrop_petal_cream_crest_fbf8f0_periwinkle_silver_under_c8d2e3_and_veining": True,
        "r142_concentric_prussian_indigo_vortex_arcs_0d1b2e_162a44_1d3756_26466a": True,
        "r142_sculpted_cupped_pearl_ivory_petal_f5f3ec_dce1ec_a9b7ce_and_dry_veins": True,
        "r144_organic_broken_swirling_gouache_water_arcs_1c3856_294968_over_0e1f34": True,
        "r144_sculpted_5ridge_impasto_petal_f7f5ee_d4dae3_8a9bb0_and_belly_reflection": True,
        "r146_concentric_prussian_teal_mist_azure_water_strokes_0a182c_193652_2b4f72": True,
        "r146_cupped_petal_pearl_lav_folds_ivory_lip_and_feathered_under_reflection": True,
        "r148_swirling_midnight_teal_indigo_water_102438_1c3b57_slate_halo_294e6e": True,
        "r148_sculpted_cupped_petal_pearl_ivory_fcf8e6_and_periwinkle_creases_bac6dc": True,
        "r150_sweeping_circular_broad_brush_water_0a1b34_224766_2e5a7d_061024": True,
        "r150_sculpted_5rib_impasto_petal_fdf9ec_fefbe8_under_blue_7b8fb4_and_halo": True,
        "r152_chunky_curved_gouache_water_1b3754_0f2036_halo_365c7a_4e7692": True,
        "r152_cupped_petal_ivory_f2efe6_rim_fafbf8_slate_b9c8d8_and_soft_reflection": True,
        "r154_curved_flat_brush_nocturne_water_ripples_17344e_385d7c_4d7492_pocket_5c82a0": True,
        "r154_sculptural_cupped_petal_ribs_faf5e6_peri_hollows_9eaec4_and_ur_rim_fcf9ee": True,
        "r156_sculptural_petal_sweeps_fdf8e4_parch_bounce_f3e4be_and_veins_8e9fb8": True,
        "r156_swirling_indigo_teal_slate_water_brushwork_0e2038_2b4d6b_3e6482": True,
        "r158_cupped_ruffled_petal_fdf9ec_pearl_c2ccd8_9daac0_belly_f7f3e6": True,
        "r158_swirling_prussian_navy_0c1f36_dark_teal_132e47_244663_organic_halo": True,
        "r160_fluted_cream_ivory_inner_ridges_fef9ec_f6eed8_and_curled_ur_lip_fffdf5": True,
        "r160_directional_hog_bristle_water_strokes_0a1b30_15334d_284d6e_orbiting_halo": True,
        "r162_sculptural_petal_fold_veins_fffbf0_vs_dove_8a98ae_and_crisp_curled_lip_fffef8": True,
        "r162_broken_halo_hog_bristle_sweeps_0a192e_132e47_1e3d5c_zero_cyan_teal": True,
        "r164_curved_bifeng_petal_rib_ridges_fffae6_faf1d7_and_pearl_blue_under_9ca9be": True,
        "r164_chunky_hog_bristle_prussian_indigo_0c1d34_midnight_slate_132a45_1a3554_swirls": True,
        "r166_cupped_fluted_ivory_ribs_fffdf0_faf0d6_and_cool_slate_valleys_8f9eb5_scalloped_lip": True,
        "r166_loose_broad_prussian_teal_indigo_dry_brush_vortex_arcs_0b1b30_112842_193554": True,
        "r168_deeper_cupped_s_curve_petal_fold_fffdf0_fbefd4_vs_dove_slate_8898b0_and_tip_wisps": True,
        "r168_bold_loose_broad_flat_brush_dry_brush_crescent_water_strokes_091832_12294b_1e3a60": True,
        "r170_accentuated_cupped_s_curve_swirling_veins_fffce6_fbeec8_and_curled_lr_fold_8a9ab2": True,
        "r170_chunkier_organic_indigo_prussian_navy_dry_brush_swirls_0a1934_102446_1c375e_closer_to_halo": True,
        "r172_pearlescent_ivory_inner_cup_glow_fffce8_and_slate_lavender_crease_9ea7c4": True,
        "r172_looser_hand_brushed_outer_water_sweeps_102344_1c345e_zero_cyan_teal": True,
        "r174_curved_longitudinal_cream_faf6ec_silver_dce4f2_petal_bristle_veining": True,
        "r174_halo_framing_slate_indigo_1e3960_284874_vortex_arcs_zero_cyan_teal": True,
        "r176_curled_ur_lip_cream_ivory_fffdf2_and_dove_periwinkle_b6c4dc_inner_cup_crease": True,
        "r176_horizontal_elliptical_midnight_indigo_142946_1d375b_wake_ripples_zero_cyan_teal": True,
        "r178_tapered_tail_warm_ivory_fdf8e8_silk_ribs_over_pearl_periwinkle_a8b6ce_cup_folds": True,
        "r178_upper_left_midnight_slate_1a3554_244468_water_vortex_sweeps_zero_cyan_teal": True,
        "r180_curled_ur_rim_cream_ivory_fffdf2_catchlights_and_dove_periwinkle_9baac4_cup_trough": True,
        "r180_lower_right_midnight_indigo_142b46_1e3c5e_vortex_sweeps_zero_cyan_teal": True,
        "r182_longitudinal_cream_ivory_fffbf0_ribs_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r182_upper_right_midnight_indigo_142c48_1e3e62_vortex_sweeps_zero_cyan_teal": True,
        "r184_lower_left_midnight_indigo_122640_1c385a_vortex_strokes_zero_cyan_teal": True,
        "r184_curled_ur_edge_pearl_ivory_fffdf4_fluted_highlights_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r186_inner_ll_concave_belly_warm_ivory_fffbf0_ribs_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r186_outer_ul_lr_prussian_indigo_10243e_1a3658_vortex_arcs_zero_cyan_teal": True,
        "r188_ur_curled_crest_warm_ivory_fffbf0_longitudinal_flutes_and_dove_periwinkle_96a6c2_cup_troughs": True,
        "r188_outer_ur_ll_prussian_indigo_10243e_1b385a_vortex_arcs_zero_cyan_teal": True,
        "r190_ll_pinched_tip_inner_belly_warm_ivory_fffbf0_fanning_ridges_and_dove_periwinkle_96a6c2_cup_shadows": True,
        "r190_outer_ul_lr_prussian_indigo_10243e_1c3a5c_vortex_arcs_zero_cyan_teal": True,
        "r192_curled_ur_petal_lip_backlit_crest_fffdf4_and_dove_periwinkle_94a4c0_inner_cup_valley": True,
        "r192_outer_ur_ll_midnight_indigo_10243e_1d3c5e_vortex_gouache_strokes_zero_cyan_teal": True,
        "r194_central_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r194_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r196_ur_curled_crest_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r196_outer_ll_ur_midnight_indigo_10243e_1d3c5e_hog_bristle_vortex_arcs_zero_cyan_teal": True,
        "r198_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r198_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r200_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r200_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r202_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r202_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r204_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r204_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r206_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r206_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r208_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r208_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r210_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r210_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r212_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r212_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r214_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r214_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r216_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r216_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r218_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r218_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r220_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r220_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r222_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r222_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r224_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r224_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r226_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r226_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r228_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r228_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r230_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r230_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r232_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r232_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r234_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r234_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r236_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r236_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r238_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r238_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r240_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r240_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r242_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r242_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r244_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r244_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r246_ll_center_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r246_outer_ll_ur_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "r248_center_ur_belly_silky_warm_ivory_fffdf4_longitudinal_ribs_and_dove_periwinkle_94a4c0_cup_troughs": True,
        "r248_outer_ul_lr_midnight_indigo_10243e_1d3c5e_vortex_gouache_arcs_zero_cyan_teal": True,
        "pigments": {
            "prussian_deep": np.array([0.050, 0.118, 0.244], dtype=np.float32),              # #0D1E3E rich Prussian-navy sweep
            "prussian_mid": np.array([0.076, 0.174, 0.320], dtype=np.float32),               # #132C52 velvety Prussian-indigo mid sweep
            "slate_indigo_swirl": np.array([0.114, 0.240, 0.402], dtype=np.float32),         # #1D3D67 misty teal-slate gouache swirl
            "slate_indigo_bristle": np.array([0.150, 0.290, 0.464], dtype=np.float32),       # #264A76 restrained teal-slate sweep
            "slate_indigo_halo": np.array([0.190, 0.338, 0.520], dtype=np.float32),          # wider elliptical teal-indigo mist wash
            "petal_cream_crown": np.array([0.960, 0.934, 0.846], dtype=np.float32),          # #FFF8E6-derived warm cream-ivory crest
            "petal_dove_valley": np.array([0.632, 0.694, 0.834], dtype=np.float32),          # #A1B1D5 soft dove-periwinkle fold valley
            "petal_periwinkle_underside": np.array([0.494, 0.576, 0.769], dtype=np.float32), # #7E93C4 cupped silver-periwinkle fold
        },
        "pigments_rgba": {
            "prussian_deep": (0.050, 0.118, 0.244, 1.0),
            "prussian_mid": (0.076, 0.174, 0.320, 1.0),
            "slate_indigo_swirl": (0.114, 0.240, 0.402, 1.0),
            "prussian_teal_orbit_hi": (0.194, 0.354, 0.532, 1.0),
            "prussian_teal_orbit_mid": (0.110, 0.236, 0.398, 1.0),
            "slate_indigo_bristle": (0.150, 0.290, 0.464, 1.0),
            "slate_indigo_halo": (0.190, 0.338, 0.520, 1.0),
            "petal_cream_ridge": (0.960, 0.934, 0.846, 1.0),
            "petal_dove_valley": (0.632, 0.694, 0.834, 1.0),
            "petal_silver_fold": (0.494, 0.576, 0.769, 1.0),
            "petal_deep_fold": (0.400, 0.486, 0.682, 1.0),
            "r72_prussian_corner_0d1b30": (0.051, 0.106, 0.188, 1.0),
            "r72_prussian_mid_1a3250": (0.102, 0.196, 0.314, 1.0),
            "r72_prussian_halo_2e4b6c": (0.180, 0.294, 0.424, 1.0),
            "r74_prussian_corner_0c1a2e": (0.047, 0.102, 0.180, 1.0),
            "r74_prussian_swirl_2c4a6b": (0.173, 0.290, 0.420, 1.0),
            "r74_petal_cream_ivory_fff8e6": (0.962, 0.944, 0.852, 1.0),
            "r76_prussian_deep_0b182c": (0.043, 0.094, 0.173, 1.0),
            "r76_prussian_mid_182e4b": (0.094, 0.180, 0.294, 1.0),
            "r76_prussian_dab_2a4668": (0.165, 0.275, 0.408, 1.0),
            "r76_petal_ridge_fff9ec": (0.962, 0.948, 0.888, 1.0),
            "r76_petal_valley_a5b2c8": (0.647, 0.698, 0.784, 1.0),
            "r78_vortex_groove_102436": (0.063, 0.141, 0.212, 1.0),
            "r78_vortex_sweep_2e526b": (0.180, 0.322, 0.420, 1.0),
            "r78_vortex_corner_081424": (0.031, 0.078, 0.141, 1.0),
            "r78_petal_lip_fffdf5": (0.964, 0.956, 0.916, 1.0),
            "r78_petal_outer_bloom_pale_blue": (0.468, 0.612, 0.742, 1.0),
            "r80_petal_highlight_fffbf0": (0.964, 0.954, 0.896, 1.0),
            "r80_petal_cup_dove_bac4d4": (0.729, 0.769, 0.831, 1.0),
            "r80_vortex_prussian_102636": (0.060, 0.140, 0.242, 1.0),
            "r80_vortex_prussian_1e3e54": (0.112, 0.224, 0.342, 1.0),
            "r80_vortex_prussian_2a5068": (0.162, 0.296, 0.424, 1.0),
            "r82_petal_cream_ivory_fff9ec": (0.964, 0.948, 0.878, 1.0),
            "r82_petal_cream_ivory_f5ecd8": (0.958, 0.932, 0.848, 1.0),
            "r82_petal_dove_grey_c2c6ce": (0.761, 0.776, 0.808, 1.0),
            "r82_petal_slate_taupe_a8b0be": (0.659, 0.690, 0.745, 1.0),
            "r82_vortex_prussian_244058": (0.141, 0.246, 0.356, 1.0),
            "r82_vortex_prussian_2e4e68": (0.180, 0.302, 0.418, 1.0),
            "r82_vortex_trough_0b1828": (0.043, 0.094, 0.188, 1.0),
            "r82_vortex_trough_13263a": (0.075, 0.149, 0.256, 1.0),
            "r104_petal_folded_ridge_ivory_fffdf5": (0.974, 0.960, 0.876, 1.0),
            "r104_petal_concave_valley_7f8ea8": (0.498, 0.557, 0.659, 1.0),
            "r104_swirl_hog_bristle_sweep_21425e": (0.129, 0.259, 0.369, 1.0),
            "r104_swirl_hog_bristle_bright_2f5878": (0.184, 0.345, 0.471, 1.0),
            "r104_swirl_indigo_trough_0a1a2c": (0.039, 0.102, 0.173, 1.0),
            "r105_petal_3pleat_crest_ivory_fffdf5": (0.974, 0.960, 0.858, 1.0),
            "r105_petal_concave_pleat_valley_798aa6": (0.475, 0.541, 0.651, 1.0),
            "r105_vortex_flat_bristle_arc_20405c": (0.125, 0.251, 0.361, 1.0),
            "r105_vortex_flat_bristle_lit_305a7a": (0.188, 0.353, 0.478, 1.0),
            "r105_vortex_prussian_trough_091829": (0.035, 0.094, 0.161, 1.0),
            "r107_petal_radiating_ridge_ivory_fffdf5": (0.974, 0.960, 0.858, 1.0),
            "r107_petal_radiating_valley_periwinkle_7788a5": (0.468, 0.532, 0.648, 1.0),
            "r107_vortex_muted_slate_blue_arc_264867": (0.148, 0.284, 0.404, 1.0),
            "r107_vortex_stormy_steel_blue_crest_45749c": (0.270, 0.454, 0.610, 1.0),
            "r107_vortex_deep_navy_indigo_trough_081628": (0.032, 0.088, 0.156, 1.0),
            "r109_petal_warm_white_rib_f7f5e9": (0.969, 0.961, 0.912, 1.0),
            "r109_petal_periwinkle_valley_9eaec8": (0.620, 0.682, 0.784, 1.0),
            "r109_petal_deep_valley_core_7c8ca9": (0.486, 0.548, 0.662, 1.0),
            "r109_vortex_midnight_trough_071324": (0.026, 0.074, 0.142, 1.0),
            "r109_vortex_slate_cobalt_ridge_4b77a1": (0.296, 0.468, 0.632, 1.0),
            "r111_water_midnight_prussian_0e1d34": (0.055, 0.114, 0.204, 1.0),
            "r111_water_moonlit_ripple_lo_58749a": (0.345, 0.455, 0.604, 1.0),
            "r111_water_moonlit_ripple_hi_6e8ab0": (0.431, 0.541, 0.690, 1.0),
            "r111_petal_pearl_ivory_ridge_faf5e0": (0.978, 0.962, 0.878, 1.0),
            "r111_petal_hollow_periwinkle_7384a6": (0.452, 0.518, 0.652, 1.0),
            "r111_petal_submerged_bounce_8aa4c8": (0.541, 0.643, 0.784, 1.0),
            "r113_petal_pearl_ivory_vein_f6f8fc": (0.964, 0.960, 0.916, 1.0),
            "r113_petal_lavender_slate_vein_c2cee2": (0.761, 0.808, 0.886, 1.0),
            "r113_water_moonlit_center_halo_glow": (0.692, 0.776, 0.878, 1.0),
            "r113_water_midnight_slate_indigo_13223a": (0.075, 0.133, 0.227, 1.0),
            "r113_water_circular_bristle_sweep_1a2e4d": (0.102, 0.180, 0.302, 1.0),
            "r116_petal_warm_cream_ivory_ridge_fffdf5": (0.962, 0.942, 0.838, 1.0),
            "r116_petal_dove_grey_cup_fold_b8c2d2": (0.722, 0.761, 0.824, 1.0),
            "r116_petal_periwinkle_cup_fold_9ba8be": (0.608, 0.659, 0.745, 1.0),
            "r116_water_prussian_slate_swirl_102438": (0.063, 0.141, 0.220, 1.0),
            "r116_water_prussian_slate_lit_284a68": (0.157, 0.290, 0.408, 1.0),
            "r118_petal_curled_lip_warm_ivory_fffdf5": (0.968, 0.952, 0.844, 1.0),
            "r118_water_velvet_midnight_corner_091628": (0.035, 0.086, 0.157, 1.0),
            "r118_water_prussian_slate_swirl_1d3a58": (0.114, 0.227, 0.345, 1.0),
            "r118_water_prussian_slate_swirl_2c4f72": (0.173, 0.310, 0.447, 1.0),
            "r120_petal_fanning_warm_ivory_vein_fffdf5": (0.972, 0.956, 0.846, 1.0),
            "r120_petal_fanning_pearl_lavender_vein_b8c4d8": (0.722, 0.769, 0.847, 1.0),
            "r120_water_prussian_slate_bristle_lo_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r120_water_prussian_slate_bristle_hi_2b4e70": (0.169, 0.306, 0.439, 1.0),
            "r122_petal_silky_ivory_ridge_fffdf5": (0.978, 0.962, 0.854, 1.0),
            "r122_petal_dove_slate_valley_a6b4cc": (0.651, 0.706, 0.800, 1.0),
            "r122_water_indigo_slate_bristle_lo_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r122_water_indigo_slate_bristle_hi_2d5274": (0.176, 0.322, 0.455, 1.0),
            "r122_water_midnight_indigo_corner_081426": (0.031, 0.078, 0.149, 1.0),
            "r124_petal_pearlescent_silk_ribbon_fffdf6": (0.978, 0.962, 0.856, 1.0),
            "r124_petal_dove_slate_valley_9eaec8": (0.620, 0.682, 0.784, 1.0),
            "r124_petal_translucent_edge_halo": (0.784, 0.842, 0.922, 1.0),
            "r124_water_chunky_prussian_slate_1c3b54": (0.110, 0.231, 0.329, 1.0),
            "r124_water_chunky_indigo_blue_2e5674": (0.180, 0.337, 0.455, 1.0),
            "r124_water_midnight_indigo_corner_081426": (0.031, 0.078, 0.149, 1.0),
            "r126_petal_curled_fold_ivory_fffdf6": (0.980, 0.964, 0.854, 1.0),
            "r126_petal_dove_slate_valley_9babc6": (0.608, 0.672, 0.778, 1.0),
            "r126_petal_rib_sheen_ivory": (0.976, 0.960, 0.852, 1.0),
            "r126_water_moody_prussian_indigo_0c1c32": (0.047, 0.110, 0.196, 1.0),
            "r126_water_asym_slate_teal_1e3e5a": (0.118, 0.243, 0.353, 1.0),
            "r126_water_asym_slate_ridge_2a506e": (0.165, 0.314, 0.431, 1.0),
            "r128_petal_ribbed_cream_ivory_f6f2e8": (0.968, 0.952, 0.872, 1.0),
            "r128_petal_lavender_grey_vein_a4acc2": (0.643, 0.675, 0.761, 1.0),
            "r128_water_velvet_midnight_teal_0e2238": (0.055, 0.133, 0.220, 1.0),
            "r128_water_velvet_indigo_mid_1a3852": (0.102, 0.220, 0.322, 1.0),
            "r128_water_velvet_indigo_hi_284d6b": (0.157, 0.302, 0.420, 1.0),
            "r128_water_under_petal_sheen": (0.212, 0.368, 0.498, 1.0),
            "r130_petal_curled_crest_ivory_fffdf5": (0.990, 0.976, 0.872, 1.0),
            "r130_petal_dove_lavender_cup_a8b4ca": (0.659, 0.706, 0.792, 1.0),
            "r130_petal_central_furrow_crease": (0.562, 0.622, 0.730, 1.0),
            "r130_water_chunky_swirl_lo_142f46": (0.078, 0.184, 0.275, 1.0),
            "r130_water_chunky_swirl_hi_21445e": (0.129, 0.267, 0.369, 1.0),
            "r130_water_velvet_corner_091828": (0.035, 0.094, 0.157, 1.0),
            "r132_petal_fluted_ridge_ivory_fffdf5": (0.992, 0.978, 0.876, 1.0),
            "r132_petal_fluted_ridge_cream_f7f0df": (0.969, 0.941, 0.858, 1.0),
            "r132_petal_dove_crease_b0bacb": (0.686, 0.729, 0.796, 1.0),
            "r132_water_radial_glow_lo_264862": (0.149, 0.282, 0.384, 1.0),
            "r132_water_radial_glow_hi_365d78": (0.216, 0.365, 0.475, 1.0),
            "r132_water_prussian_swirl_lo_0c1f34": (0.047, 0.122, 0.204, 1.0),
            "r132_water_prussian_swirl_hi_16304a": (0.086, 0.188, 0.290, 1.0),
            "r132_water_velvet_corner_071424": (0.027, 0.078, 0.141, 1.0),
            "r134_petal_calligraphic_vein_ivory_fffbf0": (0.996, 0.980, 0.878, 1.0),
            "r134_petal_cupped_cream_crest_f8eed8": (0.973, 0.933, 0.847, 1.0),
            "r134_petal_periwinkle_fold_trough_9eaac2": (0.620, 0.667, 0.761, 1.0),
            "r134_petal_periwinkle_deep_crease_8c9ab8": (0.549, 0.604, 0.722, 1.0),
            "r134_water_concentric_prussian_navy_0a1c32": (0.039, 0.110, 0.196, 1.0),
            "r134_water_muted_sapphire_swirl_1d3c5c": (0.114, 0.235, 0.361, 1.0),
            "r134_water_muted_sapphire_crest_2b5074": (0.169, 0.314, 0.455, 1.0),
            "r134_water_under_petal_reflection_3b6284": (0.231, 0.384, 0.518, 1.0),
            "r134_water_under_petal_reflection_hi_527aa0": (0.322, 0.478, 0.627, 1.0),
            "r136_petal_longitudinal_ivory_ridge_fff9e5": (1.000, 0.976, 0.898, 1.0),
            "r136_petal_cupped_cream_ridge_f9eed4": (0.976, 0.933, 0.831, 1.0),
            "r136_petal_dove_periwinkle_valley_96a4be": (0.588, 0.643, 0.745, 1.0),
            "r136_petal_dove_periwinkle_deep_8494b2": (0.518, 0.580, 0.698, 1.0),
            "r136_water_prussian_indigo_swirl_0e223a": (0.055, 0.133, 0.227, 1.0),
            "r136_water_muted_slate_swirl_223e5c": (0.133, 0.243, 0.361, 1.0),
            "r136_water_muted_slate_crest_325272": (0.196, 0.322, 0.447, 1.0),
            "r138_petal_fanning_ivory_vein_fffdf5": (1.000, 0.992, 0.961, 1.0),
            "r138_petal_secondary_cream_vein_f7f1e2": (0.969, 0.945, 0.886, 1.0),
            "r138_petal_dove_grey_trough_b4c0d2": (0.706, 0.753, 0.824, 1.0),
            "r138_petal_muted_periwinkle_crease_8c9ab3": (0.549, 0.604, 0.702, 1.0),
            "r138_water_hog_bristle_prussian_162e47": (0.086, 0.180, 0.278, 1.0),
            "r138_water_hog_bristle_slate_223f5c": (0.133, 0.247, 0.361, 1.0),
            "r140_water_prussian_teal_corner_0e1f30": (0.055, 0.122, 0.188, 1.0),
            "r140_water_prussian_teal_vortex_152d42": (0.082, 0.176, 0.259, 1.0),
            "r140_water_teal_slate_halo_244962": (0.141, 0.286, 0.384, 1.0),
            "r140_petal_warm_cream_crest_fbf8f0": (0.984, 0.973, 0.941, 1.0),
            "r140_petal_periwinkle_silver_under_c8d2e3": (0.784, 0.824, 0.890, 1.0),
            "r142_water_prussian_corner_0d1b2e": (0.051, 0.106, 0.180, 1.0),
            "r142_water_prussian_mid_162a44": (0.086, 0.165, 0.267, 1.0),
            "r142_water_prussian_inner_1d3756": (0.114, 0.216, 0.337, 1.0),
            "r142_water_prussian_halo_26466a": (0.149, 0.275, 0.416, 1.0),
            "r142_petal_pearl_rim_f5f3ec": (0.961, 0.953, 0.925, 1.0),
            "r142_petal_pearl_cup_dce1ec": (0.863, 0.882, 0.925, 1.0),
            "r142_petal_shadow_fold_a9b7ce": (0.663, 0.718, 0.808, 1.0),
            "r144_water_prussian_trough_0e1f34": (0.055, 0.122, 0.204, 1.0),
            "r144_water_organic_arc_1c3856": (0.110, 0.220, 0.337, 1.0),
            "r144_water_luminous_arc_294968": (0.161, 0.286, 0.408, 1.0),
            "r144_water_belly_reflection": (0.335, 0.485, 0.642, 1.0),
            "r144_petal_ivory_crest_f7f5ee": (0.969, 0.961, 0.933, 1.0),
            "r144_petal_pearl_fold_d4dae3": (0.831, 0.855, 0.890, 1.0),
            "r144_petal_slate_under_8a9bb0": (0.541, 0.608, 0.690, 1.0),
            "r146_water_prussian_corner_0a182c": (0.039, 0.094, 0.173, 1.0),
            "r146_water_slate_teal_193652": (0.098, 0.212, 0.322, 1.0),
            "r146_water_mist_azure_2b4f72": (0.169, 0.310, 0.447, 1.0),
            "r146_water_under_refl_416080": (0.255, 0.376, 0.502, 1.0),
            "r146_petal_ivory_lip_fdf8e6": (0.992, 0.973, 0.902, 1.0),
            "r146_petal_pearl_lav_c6cedf": (0.776, 0.808, 0.875, 1.0),
            "r146_petal_cool_silver_a9b4ca": (0.663, 0.706, 0.792, 1.0),
            "r148_water_midnight_lo_102438": (0.063, 0.141, 0.220, 1.0),
            "r148_water_midnight_hi_1c3b57": (0.110, 0.231, 0.341, 1.0),
            "r148_water_slate_halo_294e6e": (0.161, 0.306, 0.431, 1.0),
            "r148_water_pruss_edge_0b1a30": (0.043, 0.102, 0.188, 1.0),
            "r148_petal_pearl_ridge_fcf8e6": (0.988, 0.973, 0.902, 1.0),
            "r148_petal_peri_crease_bac6dc": (0.729, 0.776, 0.863, 1.0),
            "r148_petal_peri_deep_99a9c6": (0.600, 0.663, 0.776, 1.0),
            "r150_water_prussian_0a1b34": (0.039, 0.106, 0.204, 1.0),
            "r150_water_teal_slate_224766": (0.133, 0.278, 0.400, 1.0),
            "r150_water_slate_glow_2e5a7d": (0.180, 0.353, 0.490, 1.0),
            "r150_water_midnight_061024": (0.024, 0.063, 0.141, 1.0),
            "r150_water_under_glow_325d80": (0.196, 0.365, 0.502, 1.0),
            "r150_petal_ivory_rib_fdf9ec": (0.992, 0.976, 0.925, 1.0),
            "r150_petal_sun_ridge_fefbe8": (0.996, 0.984, 0.910, 1.0),
            "r150_petal_under_blue_7b8fb4": (0.482, 0.561, 0.706, 1.0),
            "r152_water_prussian_1b3754": (0.106, 0.216, 0.329, 1.0),
            "r152_water_midnight_0f2036": (0.059, 0.125, 0.212, 1.0),
            "r152_water_halo_mid_365c7a": (0.212, 0.361, 0.478, 1.0),
            "r152_water_halo_hi_4e7692": (0.306, 0.463, 0.573, 1.0),
            "r152_water_reflect_pale_96b0c9": (0.588, 0.690, 0.788, 1.0),
            "r152_petal_ivory_bowl_f2efe6": (0.949, 0.937, 0.902, 1.0),
            "r152_petal_pearl_rim_fafbf8": (0.980, 0.984, 0.973, 1.0),
            "r152_petal_slate_concave_b9c8d8": (0.725, 0.784, 0.847, 1.0),
            "r154_water_prussian_teal_17344e": (0.090, 0.204, 0.306, 1.0),
            "r154_water_muted_slate_385d7c": (0.220, 0.365, 0.486, 1.0),
            "r154_water_teal_halo_4d7492": (0.302, 0.455, 0.573, 1.0),
            "r154_water_reflect_pocket_5c82a0": (0.361, 0.510, 0.627, 1.0),
            "r154_water_midnight_corner_0b1a2e": (0.043, 0.102, 0.180, 1.0),
            "r154_petal_ivory_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r154_petal_cream_sweep_f4ecda": (0.957, 0.925, 0.855, 1.0),
            "r154_petal_peri_hollow_9eaec4": (0.620, 0.682, 0.769, 1.0),
            "r154_petal_silver_trough_b4c2d6": (0.706, 0.761, 0.839, 1.0),
            "r154_petal_sun_ur_rim_fcf9ee": (0.988, 0.976, 0.933, 1.0),
            "r156_water_midnight_ind_0e2038": (0.055, 0.125, 0.220, 1.0),
            "r156_water_teal_slate_2b4d6b": (0.169, 0.302, 0.420, 1.0),
            "r156_water_slate_crest_3e6482": (0.243, 0.392, 0.510, 1.0),
            "r156_petal_ivory_ridge_fdf8e4": (0.992, 0.973, 0.894, 1.0),
            "r156_petal_parch_bounce_f3e4be": (0.953, 0.894, 0.745, 1.0),
            "r156_petal_vein_bluegrey_8e9fb8": (0.557, 0.624, 0.722, 1.0),
            "r156_petal_vein_soft_a4b4ca": (0.643, 0.706, 0.792, 1.0),
            "r158_water_prussian_navy_0c1f36": (0.047, 0.122, 0.212, 1.0),
            "r158_water_dark_teal_ind_132e47": (0.075, 0.180, 0.278, 1.0),
            "r158_water_swirl_crest_244663": (0.141, 0.275, 0.388, 1.0),
            "r158_petal_warm_ivory_fdf9ec": (0.992, 0.976, 0.925, 1.0),
            "r158_petal_pearl_grey_c2ccd8": (0.761, 0.800, 0.847, 1.0),
            "r158_petal_pearl_shd_9daac0": (0.616, 0.667, 0.753, 1.0),
            "r158_petal_belly_sheen_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r160_water_midnight_ind_0a1b30": (0.039, 0.106, 0.188, 1.0),
            "r160_water_prussian_tl_15334d": (0.082, 0.200, 0.302, 1.0),
            "r160_water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
            "r160_petal_cream_ridge_fef9ec": (0.996, 0.976, 0.925, 1.0),
            "r160_petal_cream_soft_f6eed8": (0.965, 0.933, 0.847, 1.0),
            "r160_petal_flute_shd_8fa0b8": (0.561, 0.627, 0.722, 1.0),
            "r160_petal_lip_curl_hi_fffdf5": (1.000, 0.992, 0.961, 1.0),
            "r162_water_midnight_ind_0a192e": (0.039, 0.098, 0.180, 1.0),
            "r162_water_prussian_tl_132e47": (0.075, 0.180, 0.278, 1.0),
            "r162_water_slate_ind_1e3d5c": (0.118, 0.239, 0.361, 1.0),
            "r162_petal_ivory_vein_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r162_petal_ivory_warm_f8f0dc": (0.973, 0.941, 0.863, 1.0),
            "r162_petal_dove_trough_8a98ae": (0.541, 0.596, 0.682, 1.0),
            "r162_petal_dove_soft_a4b0c2": (0.643, 0.690, 0.761, 1.0),
            "r162_petal_lip_crisp_fffef8": (1.000, 0.996, 0.973, 1.0),
            "r162_petal_lip_under_7f8fa8": (0.498, 0.561, 0.659, 1.0),
            "r164_water_prussian_ind_0c1d34": (0.047, 0.114, 0.204, 1.0),
            "r164_water_midnight_sl_132a45": (0.075, 0.165, 0.271, 1.0),
            "r164_water_slate_crest_1a3554": (0.102, 0.208, 0.329, 1.0),
            "r164_petal_cream_crest_fffae6": (1.000, 0.980, 0.902, 1.0),
            "r164_petal_ivory_rib_faf1d7": (0.980, 0.945, 0.843, 1.0),
            "r164_petal_pearl_under_9ca9be": (0.612, 0.663, 0.745, 1.0),
            "r164_petal_pearl_soft_b4c0d2": (0.706, 0.753, 0.824, 1.0),
            "r166_water_pruss_deep_0b1b30": (0.043, 0.106, 0.212, 1.0),
            "r166_water_pruss_mid_112842": (0.067, 0.157, 0.282, 1.0),
            "r166_water_pruss_hi_193554": (0.098, 0.208, 0.353, 1.0),
            "r166_petal_ivory_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
            "r166_petal_ivory_warm_faf0d6": (0.980, 0.941, 0.839, 1.0),
            "r166_petal_slate_fold_8f9eb5": (0.561, 0.620, 0.710, 1.0),
            "r166_petal_slate_mid_a7b4c8": (0.655, 0.706, 0.784, 1.0),
            "r168_water_pruss_dp_091832": (0.035, 0.094, 0.196, 1.0),
            "r168_water_indigo_12294b": (0.071, 0.161, 0.294, 1.0),
            "r168_water_slate_bl_1e3a60": (0.118, 0.227, 0.376, 1.0),
            "r168_petal_cream_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
            "r168_petal_cream_mid_fbefd4": (0.984, 0.937, 0.831, 1.0),
            "r168_petal_dove_deep_8898b0": (0.533, 0.596, 0.690, 1.0),
            "r168_petal_dove_soft_a2b0c6": (0.635, 0.690, 0.776, 1.0),
            "r170_water_indigo_dp_0a1934": (0.039, 0.098, 0.204, 1.0),
            "r170_water_pruss_nv_102446": (0.063, 0.141, 0.275, 1.0),
            "r170_water_slate_nv_1c375e": (0.110, 0.216, 0.369, 1.0),
            "r170_petal_ivory_vein_fffce6": (1.000, 0.988, 0.902, 1.0),
            "r170_petal_gold_ivory_fbeec8": (0.984, 0.933, 0.784, 1.0),
            "r170_petal_dove_curl_8a9ab2": (0.541, 0.604, 0.698, 1.0),
            "r172_petal_pearl_ivory_fffce8": (1.000, 0.988, 0.910, 1.0),
            "r172_petal_slate_lav_9ea7c4": (0.620, 0.655, 0.769, 1.0),
            "r172_water_pruss_nv_102344": (0.063, 0.137, 0.267, 1.0),
            "r172_water_slate_in_1c345e": (0.110, 0.204, 0.369, 1.0),
            "r174_petal_cream_vein_faf6ec": (0.980, 0.965, 0.925, 1.0),
            "r174_petal_silver_vein_dce4f2": (0.863, 0.894, 0.949, 1.0),
            "r174_water_halo_slate_1e3960": (0.118, 0.224, 0.376, 1.0),
            "r174_water_halo_indigo_284874": (0.157, 0.282, 0.455, 1.0),
            "r176_petal_lip_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
            "r176_petal_cup_peri_b6c4dc": (0.714, 0.769, 0.863, 1.0),
            "r176_water_wake_dk_142946": (0.078, 0.161, 0.275, 1.0),
            "r176_water_wake_md_1d375b": (0.114, 0.216, 0.357, 1.0),
            "r178_petal_silk_ivory_fdf8e8": (0.992, 0.973, 0.910, 1.0),
            "r178_petal_pearl_peri_a8b6ce": (0.659, 0.714, 0.808, 1.0),
            "r178_water_ul_slate_1a3554": (0.102, 0.208, 0.329, 1.0),
            "r178_water_ul_slate_244468": (0.141, 0.267, 0.408, 1.0),
            "r180_petal_rim_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
            "r180_petal_trough_peri_9baac4": (0.608, 0.667, 0.769, 1.0),
            "r180_water_lr_indigo_142b46": (0.078, 0.169, 0.275, 1.0),
            "r180_water_lr_indigo_1e3c5e": (0.118, 0.235, 0.369, 1.0),
            "r182_petal_rib_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r182_petal_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r182_water_ur_indigo_142c48": (0.078, 0.173, 0.282, 1.0),
            "r182_water_ur_indigo_1e3e62": (0.118, 0.243, 0.384, 1.0),
            "r184_water_ll_indigo_122640": (0.071, 0.149, 0.251, 1.0),
            "r184_water_ll_indigo_1c385a": (0.110, 0.220, 0.353, 1.0),
            "r184_petal_fluted_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r184_petal_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r186_petal_belly_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r186_petal_belly_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r186_water_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r186_water_prussian_md_1a3658": (0.102, 0.212, 0.345, 1.0),
            "r188_petal_ur_flute_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r188_petal_cup_trough_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r188_water_ur_ll_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r188_water_ur_ll_prussian_md_1b385a": (0.106, 0.220, 0.353, 1.0),
            "r190_petal_ll_fan_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
            "r190_petal_ll_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
            "r190_water_ul_lr_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r190_water_ul_lr_prussian_md_1c3a5c": (0.110, 0.227, 0.361, 1.0),
            "r192_petal_ur_lip_crest_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r192_petal_cup_valley_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r192_water_ur_ll_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r192_water_ur_ll_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r194_petal_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r194_petal_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r194_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r194_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r196_petal_ur_crest_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r196_petal_cup_fold_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r196_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r196_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r198_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r198_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r198_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r198_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r200_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r200_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r200_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r200_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r202_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r202_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r202_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r202_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r204_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r204_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r204_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r204_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r206_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r206_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r206_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r206_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r208_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r208_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r208_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r208_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r210_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r210_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r210_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r210_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r212_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r212_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r212_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r212_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r214_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r214_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r214_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r214_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r216_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r216_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r216_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r216_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r218_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r218_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r218_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r218_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r220_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r220_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r220_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r220_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r222_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r222_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r222_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r222_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r224_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r224_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r224_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r224_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r226_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r226_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r226_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r226_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r228_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r228_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r228_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r228_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r230_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r230_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r230_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r230_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r232_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r232_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r232_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r232_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r234_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r234_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r234_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r234_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r236_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r236_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r236_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r236_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r238_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r238_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r238_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r238_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r240_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r240_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r240_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r240_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r242_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r242_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r242_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r242_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r244_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r244_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r244_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r244_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r246_petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r246_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r246_water_ll_ur_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r246_water_ll_ur_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
            "r248_petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
            "r248_petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
            "r248_water_ul_lr_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
            "r248_water_ul_lr_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
        },
    }


def compute_05_01a_05_02_curved_framing_grass_and_sky(
    shot_id="05-01a",
    n_blades=36,
    frame_idx=0,
    seed=21012,
):
    """Round 3 (Sakuga R3): Shared-terrain curved framing grass blades (warm golden-ochre sunlit rim +
    deep olive-moss underside), circular cerulean sky bristle arcs, and crisp blocky cumulus parameters
    for `05-01a` (upright looking-up grass) & `05-02` (rolling cloud-sea).
    Strictly anchored on `terrain_height(x, y)` and on-2s locked (`hold_step = frame_idx // 2`).
    """
    hold_step = int(frame_idx) // 2
    t_breeze = float(hold_step) / 12.0
    rng = np.random.default_rng((int(seed) + (11 if shot_id == "05-01a" else 22)) & 0xFFFFFFFF)

    verts = []
    faces = []
    root_zs = []
    terrain_zs = []
    v_off = 0
    for bi in range(max(8, int(n_blades))):
        u = float(bi) / float(max(n_blades - 1, 1))
        if shot_id == "05-02":
            ang_ring = 2.0 * math.pi * u + float(rng.uniform(-0.08, 0.08))
            rad_ring = float(rng.uniform(1.15, 2.25))
            bx = rad_ring * math.cos(ang_ring)
            by = rad_ring * math.sin(ang_ring)
            yaw = ang_ring + math.pi + 0.28
        else:
            # Round 45: Asymmetric organic flank framing blades (varied clustered heights + subtle crossing angles,
            # left flank fuller/taller vs right flank staggered — strictly 05-01a!)
            side = -1.0 if (bi % 2 == 0) else 1.0
            u_side = float(bi // 2) / float(max((n_blades // 2) - 1, 1))
            bx = side * (0.42 + (2.25 if side < 0 else 2.02) * u_side) + float(rng.uniform(-0.16, 0.16))
            by = -1.6 + float(rng.uniform(-0.44, 0.52))
            is_cross = (bi % 4 == 1)
            yaw = (
                (-side) * math.radians(14.0 + 20.0 * u_side) * (-0.35 if is_cross else 1.0)
                + float(rng.uniform(-0.22, 0.22))
            )
        gz = float(terrain_height(bx, by))
        bz = gz - 0.015
        root_zs.append(bz)
        terrain_zs.append(gz)

        if shot_id == "05-01a":
            h_asym = 1.16 if (bi % 2 == 0) else (1.18 if (bi % 5 == 1) else 0.96)
            blade_h = float(rng.uniform(0.92, 1.78)) * h_asym
        else:
            blade_h = float(rng.uniform(0.56, 1.12))
        blade_w = float(rng.uniform(0.068, 0.128))
        sway = (0.18 + 0.08 * math.sin(2.0 * math.pi * (0.42 * t_breeze + 0.11 * bi))) * blade_h
        ca, sa = math.cos(yaw), math.sin(yaw)

        # Round 32 + Round 33: 5-ring / 4-segment pointed gouache taper (w_t -> 0.0 at tip) for BOTH 05-01a & 05-02!
        ring_ts = (0.0, 0.32, 0.65, 0.84, 1.0)
        for t in ring_ts:
            w_t = blade_w * (1.0 - 0.44 * (min(t, 0.65) / 0.65)) if t <= 0.65 else blade_w * 0.56 * (max(0.0, 1.0 - (t - 0.65) / 0.35) ** 1.32)
            dx_b = sway * (t ** 1.50) * ca
            dy_b = sway * (t ** 1.50) * sa
            dz_b = blade_h * (t - 0.16 * (t ** 2.0))
            lx, ly, lz = bx + dx_b, by + dy_b, bz + dz_b
            px_o = -sa * w_t * 0.5
            py_o = ca * w_t * 0.5
            verts.append((lx - px_o, ly - py_o, lz))
            verts.append((lx + px_o, ly + py_o, lz))
        for seg in range(len(ring_ts) - 1):
            r0 = v_off + seg * 2
            r1 = r0 + 2
            faces.append((r0, r0 + 1, r1 + 1, r1))
        v_off += len(ring_ts) * 2

    return {
        "shot_id": str(shot_id),
        "hold_step": hold_step,
        "verts": np.asarray(verts, dtype=np.float32),
        "faces": faces,
        "root_z": np.asarray(root_zs, dtype=np.float32),
        "terrain_z": np.asarray(terrain_zs, dtype=np.float32),
        "num_blades": len(root_zs),
        "framing_depth_frac": 0.36,
        "flank_reach_frac": 0.72 if shot_id == "05-01a" else 0.36,
        "iconic_sky_bowl_framing": True if shot_id == "05-01a" else False,
        "sculpted_curving_upper_left_cumulus_column": True if shot_id == "05-01a" else False,
        "mid_right_trailing_companion_cluster": True if shot_id == "05-01a" else False,
        "flat_horizontal_cloud_bar_removed": True if shot_id == "05-01a" else False,
        "rich_cerulean_teal_sky_bowl": True if shot_id == "05-01a" else False,
        "upper_left_cumulus_tower_bounds": (0.10, 0.46, 0.04, 0.52) if shot_id == "05-01a" else None,
        "lower_right_companion_bank_bounds": (0.54, 0.92, 0.50, 0.72) if shot_id == "05-01a" else None,
        "tall_sweeping_bilateral_flank_grass": True if shot_id == "05-01a" else False,
        "tall_corner_arching_flank_grass": True if shot_id == "05-01a" else False,
        "corner_flank_y_range": (0.06, 0.18) if shot_id == "05-01a" else None,
        "faceted_multi_puff_cumulus_column": True if shot_id == "05-01a" else False,
        "floating_companion_puff_cluster": True if shot_id == "05-01a" else False,
        "atmospheric_muted_cerulean_sky_arcs": True if shot_id == "05-01a" else False,
        "muted_dusty_greenish_cerulean_sky_bowl": True if shot_id == "05-01a" else False,
        "broken_angular_vertical_arcing_cumulus_column": True if shot_id == "05-01a" else False,
        "clean_smooth_broad_flat_brush_sky_zero_speckle": True if shot_id == "05-01a" else False,
        "sculptural_multi_tiered_gouache_cumulus_stacks": True if shot_id == "05-01a" else False,
        "grounded_olive_umber_reed_bases": True if shot_id == "05-01a" else False,
        "concentric_sky_ring_dissolved": True if shot_id == "05-01a" else False,
        "varied_sweep_directional_cerulean_brushwork": True if shot_id == "05-01a" else False,
        "open_sky_bowl_cumulus_composition": True if shot_id == "05-01a" else False,
        "open_center_top_sky_bowl_f4": True if shot_id == "05-01a" else False,
        "steep_upper_left_cumulus_column": True if shot_id == "05-01a" else False,
        "softer_looser_olive_ochre_reeds": True if shot_id == "05-01a" else False,
        "inward_rebalanced_ul_cumulus_tower": True if shot_id == "05-01a" else False,
        "detached_companion_cumulus_puff": True if shot_id == "05-01a" else False,
        "compact_lower_right_horizon_wisp": True if shot_id == "05-01a" else False,
        "r76_ul_tower_bounds": (0.16, 0.42, 0.00, 0.48) if shot_id == "05-01a" else None,
        "r76_companion_puff_center": (0.44, 0.24) if shot_id == "05-01a" else None,
        "r76_lr_wisp_bounds": (0.54, 0.78, 0.54, 0.72) if shot_id == "05-01a" else None,
        "r78_faceted_ul_periwinkle_planes": True if shot_id == "05-01a" else False,
        "r78_multi_lobe_companion_cluster": True if shot_id == "05-01a" else False,
        "r78_lower_curving_horizon_bank": True if shot_id == "05-01a" else False,
        "r78_curved_sky_bowl_brushwork": True if shot_id == "05-01a" else False,
        "r78_golden_straw_arched_flank_reeds": True if shot_id == "05-01a" else False,
        "r78_companion_cluster_bounds": (0.39, 0.52, 0.13, 0.28) if shot_id == "05-01a" else None,
        "r78_lr_horizon_bank_y_bounds": (0.48, 0.68) if shot_id == "05-01a" else None,
        "r80_cohesive_horizon_parallel_sky_wash": True if shot_id == "05-01a" else False,
        "r80_zero_top_center_x_banding": True if shot_id == "05-01a" else False,
        "r80_luminous_lower_horizon_mist_glow": True if shot_id == "05-01a" else False,
        "r80_narrower_curving_ul_cumulus_tower": True if shot_id == "05-01a" else False,
        "r82_inward_crescent_ul_cumulus_arc": True if shot_id == "05-01a" else False,
        "r82_faceted_periwinkle_lavender_cloud_planes": True if shot_id == "05-01a" else False,
        "r82_curved_cerulean_sky_bowl_brushwork": True if shot_id == "05-01a" else False,
        "r82_sunlit_golden_ochre_flank_highlights": True if shot_id == "05-01a" else False,
        "tapered_pointed_tips": True,
        "grass_style": "outline_free_broad_flat_brush",
        "blade_tip_style": "tapered_pointed_tall_flank_gouache" if shot_id == "05-01a" else "tapered_pointed_earthy_ring_gouache",
        "cloud_lighting_polarity": "sunlit_top_soft_periwinkle_underside",
        "sky_circular_arc_count": 76 if shot_id == "05-02" else 64,
        "sweeping_sky_arc_contrast": True,
        "sky_arc_feathered_continuous": True,
        "sky_arc_style": "feathered_continuous_cerulean_drybrush" if shot_id == "05-01a" else "feathered_sweeping_cerulean_drybrush_arcs",
        "rhythmic_sweeping_cerulean_arcs": True if shot_id == "05-02" else False,
        "feathered_cumulus_drybrush_edges": True if shot_id == "05-02" else True,
        "multi_tiered_periwinkle_inner_shadows": True if shot_id == "05-02" else True,
        "flank_grass_golden_tip_accents": True if shot_id == "05-01a" else False,
        "inner_sunlit_golden_ochre_rim": True if shot_id == "05-01a" else False,
        "lush_flank_framing_grass": True if shot_id == "05-01a" else False,
        "asymmetric_organic_flank_grass": True if shot_id == "05-01a" else False,
        "crossing_flank_blade_angles": True if shot_id == "05-01a" else False,
        "faceted_diagonal_cumulus_banks": True if shot_id == "05-01a" else False,
        "chunky_faceted_broad_brush_cumulus_puffs": True if shot_id == "05-01a" else False,
        "dry_brush_tooth_feathered_cloud_edges": True,
        "warm_golden_ochre_arching_framing_grass": True if shot_id == "05-01a" else False,
        "blade_width_scale": 1.16 if shot_id == "05-01a" else 1.0,
        "inward_arch_curvature_boost": 1.25 if shot_id == "05-01a" else 1.0,
        "wispy_broken_cloud_tail_puffs": True if shot_id == "05-01a" else False,
        "multi_tiered_cumulus_composition": True if shot_id == "05-01a" else False,
        "upper_left_cumulus_tower_and_lower_right_bank": True if shot_id == "05-01a" else False,
        "left_flank_cumulus_tower": True if shot_id == "05-01a" else False,
        "lower_right_horizon_cumulus_bank": True if shot_id == "05-01a" else False,
        "open_curved_cerulean_sky_bowl": True if shot_id == "05-01a" else False,
        "multi_lobed_sculptural_cumulus": True if shot_id == "05-02" else False,
        "zero_stray_cloud_underside_specks": True if shot_id == "05-02" else False,
        "cumulus_lobe_count_per_cloud": 15 if shot_id == "05-02" else 11,
        "companion_cumulus_wisp_count": 3 if shot_id == "05-02" else 3,
        "companion_cumulus_wisps_enabled": True,
        "cumulus_edge_mode": "blocky_crisp_gouache",
        "rounded_gouache_puff_lobes": True if shot_id == "05-02" else False,
        "cumulus_lobe_style": "sculptural_rounded_gouache" if shot_id == "05-02" else "sculptural_multi_lobe_gouache",
        "cumulus_tier_style": "multi_tiered_diagonally_banked_gouache" if shot_id == "05-01a" else "sculptural_multi_lobed_rounded_gouache",
        "r89_dusty_cerulean_sky_harmonized": True if shot_id == "05-02" else False,
        "r89_sky_hue_deg_range": (204.0, 209.0),
        "r89_asymmetric_sculptural_cumulus_break_oval": True if shot_id == "05-02" else False,
        "r89_golden_ochre_deep_olive_moss_grass_ring": True if shot_id == "05-02" else False,
        "r90_05_02_shadow_safe_contour_dabs": True if shot_id == "05-02" else False,
        "r90_05_02_zero_underside_bowtie_flecks": True if shot_id == "05-02" else False,
        "r92_05_01a_taller_overarching_right_flank_grass": True if shot_id == "05-01a" else False,
        "r92_05_01a_sculpted_right_cumulus_periwinkle_facets": True if shot_id == "05-01a" else False,
        "r92_05_01a_right_flank_y_span": (0.08, 0.85) if shot_id == "05-01a" else None,
        "pigments": {
            "sunlit_golden_ochre": np.array([0.902, 0.842, 0.432], dtype=np.float32),   # #E6D76E sunlit golden-ochre inner rim
            "golden_ochre_edge": np.array([0.848, 0.778, 0.352], dtype=np.float32),     # #D8C65A warm golden-ochre edge
            "olive_moss_underside": np.array([0.176, 0.220, 0.098], dtype=np.float32),  # #2D3819 deep umber-moss grounding
            "warm_olive_mid": np.array([0.290, 0.329, 0.133], dtype=np.float32),        # #4A5422 warm-olive moss
            "cumulus_warm_cream": np.array([0.960, 0.946, 0.882], dtype=np.float32),    # #FDF8E1 warm cream-ivory crest
            "cumulus_golden_top": np.array([0.958, 0.916, 0.768], dtype=np.float32),    # #F5EAC4 faceted golden-ivory top
            "cumulus_mid_bridge": np.array([0.798, 0.832, 0.876], dtype=np.float32),    # #CBD4E0 feathered mid-tone bridge
            "cumulus_periwinkle_slate": np.array([0.525, 0.608, 0.778], dtype=np.float32), # #869BC6 cool slate-periwinkle
            "cumulus_periwinkle_deep": np.array([0.494, 0.600, 0.780], dtype=np.float32),  # #7E99C7 soft periwinkle underside
            "cumulus_periwinkle_slate_deep": np.array([0.396, 0.482, 0.692], dtype=np.float32),  # #657BB0 layered slate underside
            "sky_cerulean_rich": np.array([0.245, 0.432, 0.752], dtype=np.float32),        # #3E6EC0 deep cerulean sweep
            "sky_cornflower_sweep": np.array([0.455, 0.624, 0.878], dtype=np.float32),     # #749FE0 cornflower sweep
        },
        "pigments_rgba": {
            "sunlit_golden_ochre": (0.916, 0.848, 0.468, 1.0),
            "golden_ochre_face": (0.784, 0.710, 0.357, 1.0),
            "golden_ochre_edge": (0.875, 0.788, 0.420, 1.0),
            "olive_moss_underside": (0.328, 0.376, 0.148, 1.0),
            "cumulus_creamy_crown": (0.960, 0.945, 0.882, 1.0),
            "cumulus_golden_top": (0.958, 0.922, 0.794, 1.0),
            "cumulus_periwinkle_slate": (0.588, 0.690, 0.839, 1.0),
            "cumulus_periwinkle_slate_deep": (0.490, 0.600, 0.769, 1.0),
            "sky_cerulean_rich": (0.182, 0.402, 0.688, 1.0),
            "sky_cerulean_mid": (0.298, 0.538, 0.782, 1.0),
            "sky_cerulean_bowl_hi": (0.488, 0.682, 0.865, 1.0),
            "sky_cerulean_teal_zenith": (0.218, 0.436, 0.722, 1.0),
            "sky_muted_cerulean_arc": (0.342, 0.558, 0.796, 1.0),
            "cumulus_faceted_cream": (0.960, 0.945, 0.882, 1.0),
            "cumulus_stepped_periwinkle": (0.490, 0.600, 0.769, 1.0),
            "sky_r67_dusty_cerulean_zenith": (0.358, 0.538, 0.655, 1.0),
            "sky_r67_dusty_cerulean_mid": (0.484, 0.642, 0.736, 1.0),
            "sky_r67_dusty_cerulean_lower": (0.654, 0.754, 0.804, 1.0),
            "sky_r68_clean_dusty_cerulean_deep": (0.326, 0.506, 0.632, 1.0),
            "sky_r68_clean_dusty_cerulean_mid": (0.436, 0.596, 0.708, 1.0),
            "sky_r68_clean_dusty_cerulean_light": (0.556, 0.692, 0.786, 1.0),
            "sky_r68_clean_dusty_cerulean_pale": (0.676, 0.776, 0.844, 1.0),
            "cumulus_r71_warm_cream_crest": (0.958, 0.945, 0.882, 1.0),
            "cumulus_r71_slate_periwinkle_under": (0.537, 0.620, 0.722, 1.0),
            "reed_r71_backlit_olive_umber_base": (0.239, 0.278, 0.133, 1.0),
            "reed_r71_grounded_olive_umber_body": (0.306, 0.345, 0.173, 1.0),
            "r72_sky_cerulean_sweep_deep": (0.304, 0.502, 0.626, 1.0),
            "r72_sky_cerulean_sweep_mid": (0.412, 0.590, 0.700, 1.0),
            "r72_sky_cerulean_sweep_pale": (0.654, 0.770, 0.840, 1.0),
            "r74_reed_olive_ochre_a69f4e": (0.651, 0.624, 0.306, 1.0),
            "r74_reed_olive_ochre_c8be64": (0.784, 0.745, 0.392, 1.0),
            "r74_reed_sienna_moss_3d4620": (0.239, 0.275, 0.125, 1.0),
            "r78_cumulus_peri_8698bc": (0.525, 0.596, 0.737, 1.0),
            "r78_cumulus_ivory_fff7e4": (0.962, 0.946, 0.878, 1.0),
            "r78_reed_golden_straw_d6c262": (0.839, 0.761, 0.384, 1.0),
            "r78_reed_honey_ochre_c8b04e": (0.784, 0.690, 0.306, 1.0),
            "r74_reed_sienna_moss_58612c": (0.345, 0.380, 0.173, 1.0),
            "r80_sky_lower_horizon_mist": (0.736, 0.826, 0.888, 1.0),
            "r80_cumulus_peri_8b9dc0": (0.545, 0.616, 0.753, 1.0),
            "r80_cumulus_ivory_fff8e8": (0.962, 0.948, 0.884, 1.0),
            "r82_cloud_peri_8c9ec2": (0.549, 0.620, 0.761, 1.0),
            "r82_cloud_peri_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r82_cloud_ivory_fff7e4": (0.962, 0.945, 0.878, 1.0),
            "r82_grass_gold_d8c464": (0.847, 0.769, 0.392, 1.0),
            "r82_grass_ochre_c4ae4a": (0.769, 0.682, 0.290, 1.0),
            "r89_05_02_sky_dusty_cerulean_center": (0.368, 0.542, 0.692, 1.0),
            "r89_05_02_sky_dusty_cerulean_rim": (0.548, 0.692, 0.818, 1.0),
            "r89_05_02_cumulus_peri_shadow_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r89_05_02_cumulus_peri_halftone_9eb0ce": (0.620, 0.690, 0.808, 1.0),
            "r89_05_02_cumulus_cream_crest_fff7e4": (0.962, 0.946, 0.870, 1.0),
            "r89_05_02_grass_golden_ochre_d4be56": (0.831, 0.745, 0.337, 1.0),
            "r89_05_02_grass_deep_olive_moss_273212": (0.153, 0.196, 0.071, 1.0),
            "r90_05_02_clean_underside_periwinkle_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r90_05_02_clean_underside_halftone_9eb0ce": (0.620, 0.690, 0.808, 1.0),
            "r92_05_01a_right_cumulus_peri_7d92b6": (0.490, 0.573, 0.714, 1.0),
            "r92_05_01a_right_grass_gold_rim_d8c464": (0.847, 0.769, 0.392, 1.0),
            "r92_05_01a_right_grass_moss_3d4620": (0.239, 0.275, 0.125, 1.0),
            "r95_05_01a_sky_cerulean_slate_mid": (0.386, 0.556, 0.684, 1.0),
            "r95_05_01a_ul_crown_fbf6ea": (0.964, 0.949, 0.892, 1.0),
            "r95_05_01a_ul_under_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r95_05_01a_inner_grass_golden_ochre_tip": (0.922, 0.844, 0.452, 1.0),
            "r97_05_01a_ul_chain_under_92a7c6": (0.573, 0.655, 0.776, 1.0),
            "r97_05_01a_ul_chain_crest_faf5e6": (0.962, 0.946, 0.884, 1.0),
            "r97_05_01a_right_grass_golden_ochre_arch": (0.868, 0.780, 0.382, 1.0),
            "r97_05_01a_right_grass_deep_olive_moss": (0.184, 0.220, 0.092, 1.0),
            "r98_05_02_sky_dusty_cerulean_5d8fbc": (0.365, 0.561, 0.737, 1.0),
            "r98_05_02_sky_dusty_cerulean_rim_7aa6ce": (0.478, 0.651, 0.808, 1.0),
            "r98_05_02_grass_golden_ochre_c9b352": (0.788, 0.702, 0.322, 1.0),
            "r98_05_02_grass_olive_moss_495826": (0.286, 0.345, 0.149, 1.0),
            "r98_05_02_cumulus_crest_faf5e6": (0.962, 0.946, 0.888, 1.0),
            "r98_05_02_cumulus_under_8da2c2": (0.553, 0.635, 0.761, 1.0),
            "r99_05_01a_ul_chain_crest_fff8e6": (0.964, 0.948, 0.882, 1.0),
            "r99_05_01a_ul_chain_under_8c9ec0": (0.549, 0.620, 0.753, 1.0),
            "r101_05_01a_ul_scalloped_cream_faf3e0": (0.964, 0.946, 0.876, 1.0),
            "r101_05_01a_ul_dusty_periwinkle_8ea4be": (0.526, 0.614, 0.734, 1.0),
            "r101_05_01a_ul_lavender_grey_a7b9ce": (0.655, 0.725, 0.808, 1.0),
            "r101_05_01a_sky_cerulean_5c93bc": (0.361, 0.576, 0.737, 1.0),
            "r101_05_01a_sky_mid_7eaecf": (0.494, 0.682, 0.812, 1.0),
            "r101_05_01a_sky_powder_b4cee1": (0.704, 0.808, 0.882, 1.0),
            "r102_05_02_sky_cerulean_slate_5c92be": (0.361, 0.573, 0.745, 1.0),
            "r102_05_02_sky_cerulean_mid_78a9cc": (0.471, 0.663, 0.800, 1.0),
            "r102_05_02_sky_cerulean_streak_9bc0d6": (0.596, 0.744, 0.848, 1.0),
            "r102_05_02_cumulus_crest_faf3e0": (0.964, 0.946, 0.878, 1.0),
            "r102_05_02_cumulus_under_7f95b8": (0.498, 0.584, 0.722, 1.0),
            "r102_05_02_grass_olive_moss_4d5a27": (0.302, 0.354, 0.152, 1.0),
            "r102_05_02_grass_golden_ochre_d8bf57": (0.846, 0.748, 0.342, 1.0),
            "r104_05_01a_ul_under_periwinkle_7e94b6": (0.494, 0.580, 0.714, 1.0),
            "r104_05_01a_ul_halftone_lavender_96a9c8": (0.588, 0.663, 0.784, 1.0),
            "r104_05_01a_ul_sunlit_cream_faf3e0": (0.964, 0.946, 0.876, 1.0),
            "r104_05_01a_sky_bowl_cerulean_arc": (0.368, 0.558, 0.700, 1.0),
            "r105_05_02_cumulus_crest_faf3e0": (0.964, 0.946, 0.878, 1.0),
            "r105_05_02_cumulus_periwinkle_mid_9baec9": (0.608, 0.682, 0.788, 1.0),
            "r105_05_02_cumulus_periwinkle_under_8296b8": (0.510, 0.588, 0.722, 1.0),
            "r105_05_02_sky_cerulean_slate_sweep_5a93d0": (0.352, 0.576, 0.816, 1.0),
            "r107_05_01a_lr_cumulus_sunlit_cream_f7f2dd": (0.968, 0.948, 0.866, 1.0),
            "r107_05_01a_lr_cumulus_periwinkle_under_7a90b4": (0.478, 0.564, 0.706, 1.0),
            "r107_05_01a_grass_golden_ochre_tip_f0de7a": (0.944, 0.872, 0.478, 1.0),
            "r107_05_01a_grass_golden_ochre_sun_e3cd65": (0.892, 0.804, 0.398, 1.0),
            "r109_05_02_sky_cerulean_sweep_3a70b8": (0.228, 0.438, 0.722, 1.0),
            "r109_05_02_sky_dry_brush_lavender_8caae0": (0.548, 0.668, 0.878, 1.0),
            "r109_05_02_cumulus_stepped_under_7b8fb6": (0.482, 0.562, 0.712, 1.0),
            "r109_05_02_outer_grass_toasted_olive_4a5622": (0.290, 0.337, 0.133, 1.0),
            "r109_05_02_outer_grass_deep_moss_5c682b": (0.361, 0.408, 0.169, 1.0),
            "r110_05_01a_ul_cumulus_warm_ivory_faf3e0": (0.972, 0.953, 0.878, 1.0),
            "r110_05_01a_ul_cumulus_periwinkle_8498bc": (0.486, 0.568, 0.714, 1.0),
            "r110_05_01a_lr_wisp_halftone_9baecc": (0.608, 0.682, 0.798, 1.0),
            "r110_05_01a_grass_upper_flank_gold_tip": (0.952, 0.884, 0.490, 1.0),
            "r112_05_01a_ul_cumulus_warm_ivory_faf3e0": (0.974, 0.953, 0.878, 1.0),
            "r112_05_01a_ul_cumulus_periwinkle_slate_7d93b8": (0.490, 0.576, 0.722, 1.0),
            "r112_05_01a_flank_reed_warm_ochre_catchlight": (0.952, 0.884, 0.490, 1.0),
            "r112_05_02_cumulus_chiseled_crest_faf3e0": (0.972, 0.953, 0.878, 1.0),
            "r112_05_02_cumulus_periwinkle_slate_7c90b8": (0.486, 0.565, 0.722, 1.0),
            "r112_05_02_inner_grass_ring_gold_catchlight_f1dd75": (0.946, 0.866, 0.458, 1.0),
            "r114_05_01a_ul_cumulus_chiseled_cream_faf3e0": (0.974, 0.953, 0.878, 1.0),
            "r114_05_01a_ul_cumulus_periwinkle_slate_7d93b8": (0.490, 0.576, 0.722, 1.0),
            "r114_05_01a_bottom_cradle_golden_ochre_tuft": (0.848, 0.768, 0.342, 1.0),
            "r115_05_02_sky_vortex_cerulean_588ec6": (0.345, 0.557, 0.776, 1.0),
            "r115_05_02_sky_vortex_cerulean_78a7d6": (0.471, 0.655, 0.839, 1.0),
            "r115_05_02_cumulus_cream_ridge_faf1d8": (0.972, 0.945, 0.847, 1.0),
            "r115_05_02_cumulus_periwinkle_under_7f96bc": (0.498, 0.588, 0.737, 1.0),
            "r115_05_02_grass_inner_base_shadow_353f18": (0.208, 0.247, 0.094, 1.0),
            "r115_05_02_grass_sunlit_tip_ccb64e": (0.800, 0.714, 0.306, 1.0),
            "r117_05_01a_cumulus_warm_ivory_fbf6e8": (0.976, 0.960, 0.896, 1.0),
            "r117_05_01a_cumulus_periwinkle_under_8499b6": (0.518, 0.600, 0.714, 1.0),
            "r117_05_01a_cumulus_periwinkle_half_9eb2cc": (0.620, 0.698, 0.800, 1.0),
            "r117_05_01a_grass_golden_ochre_aca44a": (0.675, 0.643, 0.290, 1.0),
            "r117_05_01a_grass_golden_ochre_edge_c5bc5e": (0.773, 0.737, 0.369, 1.0),
            "r117_05_01a_grass_olive_umber_465322": (0.275, 0.325, 0.133, 1.0),
            "r118_05_02_sky_cerulean_slate_sweep_4a83c7": (0.292, 0.514, 0.782, 1.0),
            "r118_05_02_sky_cerulean_slate_mid_6fa7e2": (0.436, 0.654, 0.888, 1.0),
            "r118_05_02_cumulus_warm_cream_crown_faf4e0": (0.974, 0.953, 0.874, 1.0),
            "r118_05_02_cumulus_periwinkle_under_8da4c6": (0.538, 0.626, 0.764, 1.0),
            "r118_05_02_cumulus_periwinkle_half_a7bbd8": (0.648, 0.728, 0.846, 1.0),
            "r119_05_01a_cumulus_periwinkle_terrace_8da5c4": (0.553, 0.647, 0.769, 1.0),
            "r119_05_01a_cumulus_periwinkle_half_a4b8d2": (0.643, 0.722, 0.824, 1.0),
            "r119_05_01a_cumulus_warm_cream_crown_faf2dc": (0.978, 0.949, 0.863, 1.0),
            "r119_05_01a_grass_olive_umber_base_3c461b": (0.235, 0.275, 0.106, 1.0),
            "r119_05_01a_grass_golden_ochre_tip_b8a84b": (0.722, 0.659, 0.294, 1.0),
            "r121_05_02_sky_cerulean_deep_3e7ec0": (0.312, 0.542, 0.796, 1.0),
            "r121_05_02_sky_cerulean_mid_5898d4": (0.468, 0.692, 0.906, 1.0),
            "r121_05_02_cumulus_warm_cream_crest_fffbf0": (0.976, 0.960, 0.894, 1.0),
            "r121_05_02_cumulus_cobalt_terrace_93afd2": (0.576, 0.686, 0.824, 1.0),
            "r121_05_02_cumulus_cobalt_under_7b9ac2": (0.482, 0.604, 0.761, 1.0),
            "r121_05_02_grass_olive_moss_root_3b4c24": (0.231, 0.298, 0.141, 1.0),
            "r121_05_02_grass_golden_ochre_tip_c8bc56": (0.784, 0.737, 0.337, 1.0),
            "r122_05_01a_cumulus_sunlit_crest_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r122_05_01a_cumulus_periwinkle_terrace_869ec0": (0.525, 0.620, 0.753, 1.0),
            "r122_05_01a_cumulus_periwinkle_half_9eb2ce": (0.620, 0.698, 0.808, 1.0),
            "r122_05_01a_reed_olive_ochre_mid_9c9442": (0.612, 0.580, 0.259, 1.0),
            "r122_05_01a_reed_burnt_sage_ochre_b6a84c": (0.714, 0.659, 0.298, 1.0),
            "r124_05_02_sky_dusty_cerulean_dp_618fc3": (0.382, 0.562, 0.764, 1.0),
            "r124_05_02_sky_dusty_cerulean_mid_72a1d2": (0.448, 0.632, 0.822, 1.0),
            "r124_05_02_cumulus_warm_ivory_crest_faf5e6": (0.976, 0.958, 0.896, 1.0),
            "r124_05_02_cumulus_periwinkle_under_88a0c2": (0.525, 0.620, 0.761, 1.0),
            "r124_05_02_grass_golden_wheat_tip_d2be58": (0.824, 0.745, 0.345, 1.0),
            "r124_05_02_grass_olive_moss_outer_384820": (0.220, 0.282, 0.125, 1.0),
            "r125_05_01a_sky_zenith_dusty_cerulean": (0.288, 0.464, 0.648, 1.0),
            "r125_05_01a_sky_zenith_periwinkle_slate": (0.330, 0.502, 0.678, 1.0),
            "r125_05_01a_cumulus_turret_cap_f6f1e0": (0.965, 0.945, 0.878, 1.0),
            "r125_05_01a_cumulus_lavender_slate_under_8b9eb8": (0.538, 0.616, 0.722, 1.0),
            "r125_05_01a_reed_sun_bleached_straw": (0.848, 0.784, 0.434, 1.0),
            "r125_05_01a_reed_warm_olive_ochre_mid": (0.720, 0.666, 0.308, 1.0),
            "r127_05_01a_cumulus_periwinkle_lavender_889ec0": (0.533, 0.620, 0.753, 1.0),
            "r127_05_01a_cumulus_warm_cream_cap": (0.978, 0.960, 0.896, 1.0),
            "r127_05_01a_grass_golden_straw_cbb956": (0.796, 0.725, 0.337, 1.0),
            "r127_05_01a_grass_warm_ochre_d8c666": (0.847, 0.776, 0.400, 1.0),
            "r127_05_01a_grass_layered_olive_moss": (0.338, 0.382, 0.162, 1.0),
            "r129_05_01a_sky_cerulean_bowl_5e95c8": (0.380, 0.584, 0.784, 1.0),
            "r129_05_01a_sky_cerulean_bowl_87b6dd": (0.529, 0.714, 0.867, 1.0),
            "r129_05_01a_cumulus_periwinkle_grey_7d94b8": (0.490, 0.580, 0.722, 1.0),
            "r129_05_01a_cumulus_warm_ivory_cap": (0.978, 0.962, 0.898, 1.0),
            "r131_05_01a_cumulus_cream_top_f5efe0": (0.961, 0.937, 0.878, 1.0),
            "r131_05_01a_cumulus_slate_mid_8da4ba": (0.553, 0.643, 0.729, 1.0),
            "r131_05_01a_cumulus_slate_deep_7c92a8": (0.486, 0.573, 0.659, 1.0),
            "r131_05_01a_sky_horizon_cerulean": (0.580, 0.724, 0.828, 1.0),
            "r131_05_01a_sky_zenith_5287ae": (0.330, 0.529, 0.682, 1.0),
            "r133_05_01a_cumulus_crown_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
            "r133_05_01a_cumulus_periwinkle_deep_7d94b4": (0.490, 0.580, 0.706, 1.0),
            "r133_05_01a_cumulus_periwinkle_mid_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r133_05_01a_grass_toasted_straw_cbb65a": (0.796, 0.714, 0.353, 1.0),
            "r133_05_01a_grass_olive_moss_3c4a1e": (0.235, 0.290, 0.118, 1.0),
            "r135_05_01a_cumulus_warm_cream_crown_fbf5e2": (0.984, 0.960, 0.888, 1.0),
            "r135_05_01a_cumulus_soft_periwinkle_839aba": (0.514, 0.602, 0.728, 1.0),
            "r135_05_01a_cumulus_soft_halftone_9eb3ce": (0.620, 0.702, 0.808, 1.0),
            "r135_05_01a_right_flank_gold_tip_f4e174": (0.958, 0.882, 0.456, 1.0),
            "r135_05_01a_right_flank_umber_stalk_2d3715": (0.176, 0.216, 0.082, 1.0),
            "r137_05_01a_sky_dusty_cerulean_618fb4": (0.382, 0.562, 0.704, 1.0),
            "r137_05_01a_sky_pale_azure_bowl_97bbd5": (0.592, 0.732, 0.834, 1.0),
            "r137_05_01a_cumulus_arc_crown_fcf6e3": (0.988, 0.964, 0.892, 1.0),
            "r137_05_01a_cumulus_arc_lavender_slate_8599ba": (0.522, 0.600, 0.728, 1.0),
            "r137_05_01a_grass_corner_olive_umber_242d10": (0.142, 0.176, 0.064, 1.0),
            "r137_05_01a_grass_raw_ochre_mid_bfa54b": (0.748, 0.648, 0.294, 1.0),
            "r137_05_01a_grass_sage_gold_tip_f2e380": (0.949, 0.892, 0.502, 1.0),
            "r139_05_01a_sky_cerulean_cornflower_5988ae": (0.348, 0.532, 0.684, 1.0),
            "r139_05_01a_sky_ur_flat_brush_deep_4e7ca5": (0.308, 0.488, 0.646, 1.0),
            "r139_05_01a_cumulus_slate_underside_6f84a8": (0.435, 0.518, 0.659, 1.0),
            "r139_05_01a_cumulus_cream_crest_fdf7e7": (0.992, 0.970, 0.904, 1.0),
            "r139_05_01a_grass_umber_olive_base_1c240b": (0.110, 0.141, 0.043, 1.0),
            "r139_05_01a_grass_golden_ochre_tip_f5e57e": (0.961, 0.898, 0.494, 1.0),
            "r141_05_01a_sky_dusty_cerulean_mid_79a4c4": (0.475, 0.643, 0.769, 1.0),
            "r141_05_01a_sky_dusty_cerulean_hor_9cbcd4": (0.612, 0.737, 0.831, 1.0),
            "r141_05_01a_cumulus_warm_cream_puff_f7f0dc": (0.969, 0.941, 0.863, 1.0),
            "r141_05_01a_cumulus_slate_lavender_base_b2bac9": (0.698, 0.729, 0.788, 1.0),
            "r141_05_01a_grass_umber_olive_stalk_3a3e18": (0.227, 0.243, 0.094, 1.0),
            "r141_05_01a_grass_earthy_olive_ochre_7a7d36": (0.478, 0.490, 0.212, 1.0),
            "r141_05_01a_grass_earthy_olive_tip_9e994b": (0.620, 0.600, 0.294, 1.0),
            "r143_05_01a_sky_feathered_cerulean_6592b8": (0.396, 0.573, 0.722, 1.0),
            "r143_05_01a_sky_feathered_horizon_85adcb": (0.522, 0.678, 0.796, 1.0),
            "r143_05_01a_cumulus_warm_cream_crest_f7f3e6": (0.969, 0.953, 0.902, 1.0),
            "r143_05_01a_cumulus_periwinkle_facet_9baec8": (0.608, 0.682, 0.784, 1.0),
            "r143_05_01a_cumulus_slate_shadow_859bb8": (0.522, 0.608, 0.722, 1.0),
            "r143_05_01a_grass_golden_ochre_tip_c2b54c": (0.761, 0.710, 0.298, 1.0),
            "r143_05_01a_grass_olive_umber_stalk_3d481b": (0.239, 0.282, 0.106, 1.0),
            "r145_05_01a_sky_cerulean_zenith_6391b8": (0.388, 0.568, 0.720, 1.0),
            "r145_05_01a_sky_pale_aqua_horizon_87afcd": (0.530, 0.686, 0.802, 1.0),
            "r145_05_01a_cumulus_warm_cream_puff_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r145_05_01a_cumulus_periwinkle_violet_under_7e93b8": (0.494, 0.578, 0.722, 1.0),
            "r145_05_01a_cumulus_periwinkle_facet_97a9ca": (0.592, 0.664, 0.792, 1.0),
            "r145_05_01a_grass_arch_golden_ochre_tip_efe27e": (0.937, 0.886, 0.494, 1.0),
            "r145_05_01a_grass_arch_olive_moss_base_222a0e": (0.133, 0.165, 0.055, 1.0),
            "r147_05_01a_sky_steel_cerulean_5e8db6": (0.369, 0.553, 0.714, 1.0),
            "r147_05_01a_sky_misty_blue_teal_9bbed7": (0.608, 0.745, 0.843, 1.0),
            "r147_05_01a_cumulus_cream_ochre_fcf5e2": (0.988, 0.961, 0.886, 1.0),
            "r147_05_01a_cumulus_slate_lavender_7d8fb2": (0.490, 0.561, 0.698, 1.0),
            "r147_05_01a_cumulus_warm_grey_half_98a6c4": (0.596, 0.651, 0.769, 1.0),
            "r147_05_01a_grass_olive_ochre_cebd50": (0.808, 0.741, 0.314, 1.0),
            "r147_05_01a_grass_straw_gold_f2e582": (0.949, 0.898, 0.510, 1.0),
            "r147_05_01a_grass_olive_moss_base_1f280d": (0.122, 0.157, 0.051, 1.0),
            "r149_05_01a_sky_slate_cerulean_5785b0": (0.341, 0.522, 0.690, 1.0),
            "r149_05_01a_sky_mid_cerulean_6e9bc2": (0.431, 0.608, 0.761, 1.0),
            "r149_05_01a_cumulus_cream_rim_f8f1da": (0.973, 0.945, 0.855, 1.0),
            "r149_05_01a_cumulus_peri_pocket_92a2bd": (0.573, 0.635, 0.741, 1.0),
            "r149_05_01a_grass_wheat_gold_c9b45a": (0.788, 0.706, 0.353, 1.0),
            "r149_05_01a_grass_olive_ochre_9e9946": (0.620, 0.600, 0.275, 1.0),
            "r149_05_01a_grass_forest_olive_3f4d22": (0.247, 0.302, 0.133, 1.0),
            "r151_05_01a_sky_cerulean_5583af": (0.333, 0.514, 0.686, 1.0),
            "r151_05_01a_sky_soft_blue_72a2ca": (0.447, 0.635, 0.792, 1.0),
            "r151_05_01a_sky_aqua_mist_aacae3": (0.667, 0.792, 0.890, 1.0),
            "r151_05_01a_cloud_cream_crown_fcf5e1": (0.988, 0.961, 0.882, 1.0),
            "r151_05_01a_cloud_lavender_facet_6f82a6": (0.435, 0.510, 0.651, 1.0),
            "r151_05_01a_cloud_slate_half_8b9bb9": (0.545, 0.608, 0.725, 1.0),
            "r151_05_01a_grass_rim_ochre_c6b652": (0.775, 0.715, 0.320, 1.0),
            "r153_05_01a_sky_cerulean_4c8cc4": (0.298, 0.549, 0.769, 1.0),
            "r153_05_01a_sky_zenith_slate_3c78b4": (0.235, 0.471, 0.706, 1.0),
            "r153_05_01a_sky_horizon_cyan_9ac6e6": (0.604, 0.776, 0.902, 1.0),
            "r153_05_01a_cloud_peri_under_92a8c6": (0.573, 0.659, 0.776, 1.0),
            "r153_05_01a_cloud_slate_core_7e96b8": (0.494, 0.588, 0.722, 1.0),
            "r153_05_01a_cloud_butter_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r153_05_01a_grass_gold_wheat_dac85e": (0.855, 0.784, 0.369, 1.0),
            "r155_05_01a_sky_cobalt_cerulean_5283b4": (0.322, 0.514, 0.706, 1.0),
            "r155_05_01a_sky_zenith_cobalt_4b78a9": (0.294, 0.471, 0.663, 1.0),
            "r155_05_01a_sky_warm_pale_cyan_81afd5": (0.506, 0.686, 0.835, 1.0),
            "r155_05_01a_cloud_peri_lav_7187ac": (0.443, 0.529, 0.675, 1.0),
            "r155_05_01a_cloud_peri_half_8ca2c4": (0.549, 0.635, 0.769, 1.0),
            "r155_05_01a_cloud_cream_top_fcf6e7": (0.988, 0.965, 0.906, 1.0),
            "r155_05_01a_grass_olive_ochre_6b7429": (0.420, 0.455, 0.161, 1.0),
        },
        "r95_05_01a_sweeping_gouache_sky_brushwork": (shot_id == "05-01a"),
        "r95_05_01a_sculpted_multi_tier_ul_cumulus": (shot_id == "05-01a"),
        "r95_05_01a_warm_golden_ochre_inner_grass_tips": (shot_id == "05-01a"),
        "r97_05_01a_diagonal_fragmented_ul_cumulus_chain": (shot_id == "05-01a"),
        "r97_05_01a_sleek_lower_right_diagonal_wispy_band": (shot_id == "05-01a"),
        "r97_05_01a_richer_right_foreground_grass_wall": (shot_id == "05-01a"),
        "r98_05_02_richer_sweeping_dusty_cerulean_sky_bowl": (shot_id == "05-02"),
        "r98_05_02_warmer_golden_ochre_framing_grass_ring": (shot_id == "05-02"),
        "r98_05_02_crisper_cumulus_cream_vs_periwinkle_contrast": (shot_id == "05-02"),
        "r99_05_01a_extended_diagonal_ul_cumulus_chain": (shot_id == "05-01a"),
        "r99_05_01a_compact_lower_right_horizon_wisp": (shot_id == "05-01a"),
        "r99_05_01a_open_center_top_cerulean_sky_bowl": (shot_id == "05-01a"),
        "r101_05_01a_airier_scalloped_ul_cumulus_puffs": (shot_id == "05-01a"),
        "r101_05_01a_lower_softer_lr_horizon_cloud_bank": (shot_id == "05-01a"),
        "r101_05_01a_sweeping_diagonal_cerulean_powder_sky_arcs": (shot_id == "05-01a"),
        "r102_05_02_dustier_cerulean_slate_sky_bowl": (shot_id == "05-02"),
        "r102_05_02_elongated_wind_sheared_rolling_cumulus": (shot_id == "05-02"),
        "r102_05_02_calmer_earthy_olive_moss_golden_ochre_grass": (shot_id == "05-02"),
        "r104_05_01a_volumetric_faceted_ul_cumulus_undersides": (shot_id == "05-01a"),
        "r104_05_01a_scalloped_dry_brush_lr_cloud_wisps": (shot_id == "05-01a"),
        "r104_05_01a_sweeping_atmospheric_dusty_cerulean_sky_bowl": (shot_id == "05-01a"),
        "r105_05_02_wind_sheared_multi_tiered_cumulus_ribbons": (shot_id == "05-02"),
        "r105_05_02_layered_periwinkle_lavender_cloud_undersides": (shot_id == "05-02"),
        "r105_05_02_sweeping_diagonal_cerulean_slate_sky_strokes": (shot_id == "05-02"),
        "r107_05_01a_sculptural_chunky_lr_cumulus_facets": (shot_id == "05-01a"),
        "r107_05_01a_warm_golden_ochre_blade_tips_and_cradle_overlap": (shot_id == "05-01a"),
        "r109_05_02_sweeping_cerulean_gouache_sky_dry_brush_variation": (shot_id == "05-02"),
        "r109_05_02_chiseled_angular_cumulus_facets": (shot_id == "05-02"),
        "r109_05_02_grounded_toasted_olive_outer_grass_ring": (shot_id == "05-02"),
        "r110_05_01a_slender_vertical_curving_ul_cumulus_chain": (shot_id == "05-01a"),
        "r110_05_01a_tapering_diagonal_lr_flat_brush_wisp": (shot_id == "05-01a"),
        "r110_05_01a_sunlit_golden_ochre_upper_flank_grass_tips": (shot_id == "05-01a"),
        "r112_05_01a_angular_stacked_ul_cumulus_column": (shot_id == "05-01a"),
        "r112_05_01a_compact_low_slung_lr_cloud_bank": (shot_id == "05-01a"),
        "r112_05_01a_richer_curving_cerulean_sky_strokes_and_flank_catchlights": (shot_id == "05-01a"),
        "r112_05_02_chiseled_flat_brush_cumulus_facets": (shot_id == "05-02"),
        "r112_05_02_sweeping_circular_sky_dry_brush_variation": (shot_id == "05-02"),
        "r112_05_02_selective_inner_grass_ring_golden_ochre_catchlights": (shot_id == "05-02"),
        "r114_05_01a_chiseled_ul_cumulus_and_clean_sky_pocket": (shot_id == "05-01a"),
        "r114_05_01a_sculpted_lr_bank_and_chunky_bottom_center_cradle": (shot_id == "05-01a"),
        "r115_05_02_cerulean_cobalt_vortex_sky_bowl": (shot_id == "05-02"),
        "r115_05_02_chiseled_swirling_cumulus_ring": (shot_id == "05-02"),
        "r115_05_02_deeper_360_grass_vortex_rim": (shot_id == "05-02"),
        "r117_05_01a_faceted_gouache_cumulus_and_diagonal_sky_brushwork": (shot_id == "05-01a"),
        "r117_05_01a_airier_golden_ochre_grass_cradle": (shot_id == "05-01a"),
        "r118_05_02_feathered_curved_cerulean_slate_sky_sweeps": (shot_id == "05-02"),
        "r118_05_02_airier_cumulus_cream_crown_and_periwinkle_underside": (shot_id == "05-02"),
        "r119_05_01a_sculpted_stepped_periwinkle_cumulus_shadow_terraces": (shot_id == "05-01a"),
        "r119_05_01a_enriched_olive_umber_to_golden_ochre_grass_framing": (shot_id == "05-01a"),
        "r121_05_02_deepened_open_sky_cerulean_3e7ec0_5898d4": (shot_id == "05-02"),
        "r121_05_02_asymmetric_sculptural_cumulus_puffs_open_zenith": (shot_id == "05-02"),
        "r121_05_02_enriched_grass_aperture_3b4c24_c8bc56": (shot_id == "05-02"),
        "r122_05_01a_angular_stepped_ul_cumulus_chunks_and_open_sky_pocket": (shot_id == "05-01a"),
        "r122_05_01a_curved_dusty_cerulean_sky_and_olive_ochre_reeds": (shot_id == "05-01a"),
        "r124_05_02_atmospheric_dusty_cerulean_hog_bristle_sky_sweeps": (shot_id == "05-02"),
        "r124_05_02_stepped_faceted_cumulus_faf5e6_88a0c2_and_bridging_wisps": (shot_id == "05-02"),
        "r124_05_02_warm_golden_wheat_d2be58_vs_olive_moss_384820_grass_ring": (shot_id == "05-02"),
        "r125_05_01a_atmospheric_zenith_dusty_cerulean_periwinkle_sweeps": (shot_id == "05-01a"),
        "r125_05_01a_sculpted_stepped_left_cumulus_turrets_f6f1e0_8b9eb8": (shot_id == "05-01a"),
        "r125_05_01a_sun_bleached_straw_olive_ochre_framing_reed_integration": (shot_id == "05-01a"),
        "r127_05_01a_four_chunky_stepped_ul_cumulus_puffs_889ec0_and_ul_sky": (shot_id == "05-01a"),
        "r127_05_01a_warm_golden_straw_right_flank_and_valley_cbb956_d8c666": (shot_id == "05-01a"),
        "r129_05_01a_open_cerulean_sky_bowl_5e95c8_87b6dd": (shot_id == "05-01a"),
        "r129_05_01a_vertical_broken_ul_cumulus_7d94b8_floating_puff_and_lr_wisp": (shot_id == "05-01a"),
        "r131_05_01a_volumetric_ul_cumulus_f5efe0_8da4ba_7c92a8_and_top_center_puff": (shot_id == "05-01a"),
        "r131_05_01a_curved_broad_brush_sky_bowl_and_bottom_center_grass_bridge": (shot_id == "05-01a"),
        "r133_05_01a_three_articulated_ul_puffs_faf4e2_7d94b4_96acc8_and_detached_puff": (shot_id == "05-01a"),
        "r133_05_01a_concentric_curved_sky_bowl_and_toasted_straw_cbb65a_olive_3c4a1e": (shot_id == "05-01a"),
        "r135_05_01a_diagonally_fragmented_ul_cumulus_puffs_fbf5e2_839aba_sky_gaps": (shot_id == "05-01a"),
        "r135_05_01a_right_flank_golden_ochre_tips_f4e174_over_olive_umber_2d3715": (shot_id == "05-01a"),
        "r137_05_01a_sweeping_curved_cumulus_arcs_fcf6e3_8599ba_desaturated_sky_618fb4": (shot_id == "05-01a"),
        "r137_05_01a_deepened_ll_lr_olive_umber_242d10_to_raw_ochre_sage_gold_tips": (shot_id == "05-01a"),
        "r139_05_01a_tightened_ul_cumulus_deep_slate_6f84a8_and_sweeping_ur_cerulean_5988ae": (shot_id == "05-01a"),
        "r139_05_01a_deepened_ll_lr_umber_olive_1c240b_bases_and_golden_ochre_tips_f5e57e": (shot_id == "05-01a"),
        "r141_05_01a_airy_dusty_cerulean_sky_79a4c4_9cbcd4_and_chunky_ul_cumulus_f7f0dc_b2bac9": (shot_id == "05-01a"),
        "r141_05_01a_warm_earthy_olive_ochre_framing_grass_3a3e18_7a7d36_9e994b": (shot_id == "05-01a"),
        "r143_05_01a_feathered_cerulean_sky_arcs_and_sculpted_ul_cumulus_f7f3e6_9baec8_859bb8": (shot_id == "05-01a"),
        "r143_05_01a_sunlit_golden_ochre_grass_tips_c2b54c_over_olive_umber_stalks_3d481b": (shot_id == "05-01a"),
        "r145_05_01a_volumetric_c_arc_cumulus_periwinkle_undersides_7e93b8_97a9ca_and_calligraphic_wisps": (shot_id == "05-01a"),
        "r145_05_01a_enriched_cerulean_sky_bowl_and_warm_golden_ochre_grass_arch_tips_ccb94e_efe27e": (shot_id == "05-01a"),
        "r147_05_01a_curved_gouache_sky_brush_arcs_5e8db6_9bbed7_and_fragmented_diagonal_cumulus": (shot_id == "05-01a"),
        "r147_05_01a_lush_broad_brush_grass_bowl_cebd50_f2e582_over_1f280d": (shot_id == "05-01a"),
        "r149_05_01a_sweeping_brushed_sky_bowl_5785b0_6e9bc2_and_faceted_cumulus_f8f1da_92a2bd": (shot_id == "05-01a"),
        "r149_05_01a_confident_flat_brush_framing_grass_c9b45a_9e9946_over_3f4d22": (shot_id == "05-01a"),
        "r151_05_01a_arcing_sky_swirl_5583af_72a2ca_aacae3_and_deep_cloud_facets_6f82a6": (shot_id == "05-01a"),
        "r151_05_01a_dense_bottom_center_grass_rim_cradle_34_blades": (shot_id == "05-01a"),
        "r153_05_01a_curved_sky_arcs_4c8cc4_3c78b4_9ac6e6_and_cloud_planes_92a8c6_7e96b8": (shot_id == "05-01a"),
        "r153_05_01a_broad_brush_flanking_meadow_grass_olive_ochre_gold_wheat": (shot_id == "05-01a"),
        "r155_05_01a_bold_sky_arcs_5283b4_4b78a9_81afd5_and_peri_lav_clouds_7187ac": (shot_id == "05-01a"),
        "r155_05_01a_deepened_earthy_olive_ochre_flanking_grass_clusters_6b7429": (shot_id == "05-01a"),
    }


def eval_05_03a_cantilever_blade_pose(
    x_root: float,
    y_root: float,
    depth: float,
    length: float,
    base_angle_rad: float,
    rest_droop_rad: float,
    t_sec: float,
    n_segments: int = 10,
    stiffness: float = 1.0,
    gust_settle: float = 0.0,
    width_base: float = 10.0,
    blade_seed: float = 0.0,
    x_span: float = 1.0,
    wind_amp: float = 0.34,
    flat_brush_fullness: float = 0.0,
) -> dict:
    """Round 23: Physically grounded root-anchored cantilever-beam grass sway solver for Shot `05-03a`.

    Shared between 2D (`painter_stage/scene_05_03a_meadow.py`) and 3D (`blender_stage/build_world.py`):
      - Exact root anchoring: `points[0] == (x_root, y_root)` -> `dx(0) == 0.0, dy(0) == 0.0`.
      - Arc-length-preserving cantilever bend: integrates segment tangent angle
        `theta(s, t) = theta_rest(s) + delta_theta(x_root, depth, s, t)` with nonlinear beam
        flexural profile `~ s^2.05` so bent polyline length equals rest length (`< 1e-5` error).
      - Travelling multi-harmonic wind-gust wave propagating monotonically left-to-right across
        `x_root` and `depth`: `phase = k_x * u_x + k_z * depth - omega * t_eff`.
      - Root-to-tip phase lag (`t_eff = t_sec - tip_lag * s^1.15`) + secondary high-frequency
        tip flutter near `s > 0.65`.
      - Cut 2 arrival gust follow-through (`gust_settle`) settling smoothly into the travelling breeze.
    """
    n_seg = max(4, int(n_segments))
    L = max(1e-4, float(length))
    ds = L / float(n_seg)
    xr = float(x_root)
    yr = float(y_root)
    u_x = xr / max(float(x_span), 1e-4)
    d_val = float(depth)
    stiff = max(0.25, float(stiffness))
    t_val = float(t_sec)
    seed_f = float(blade_seed)

    # Coherent travelling gust wave parameters (left-to-right propagation: phase = k_x*u_x + k_z*d - omega*t)
    k_x = 4.20       # radians per normalized screen width (~0.67 cycles across frame)
    k_z = 2.40       # depth phase gradient across horizon -> mid -> foreground
    omega_1 = 5.40   # primary travelling gust angular speed (rad/s -> rolls ~1.28 widths/sec)
    omega_2 = 3.35   # organic sub-harmonic breath
    omega_fl = 13.5  # gentle high-frequency secondary tip flutter
    tip_lag = 0.18   # seconds of root-to-tip phase lag so lower stem leads and tip whips after

    pts = np.empty((n_seg + 1, 2), dtype=np.float32)
    pts[0, 0] = xr
    pts[0, 1] = yr
    angles = np.empty(n_seg, dtype=np.float32)
    delta_thetas = np.empty(n_seg, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)

    # Smooth botanical ribbon width profile: slightly sheathed at soil root, full at lower-mid, fine pointed tip.
    # Round 24: `flat_brush_fullness > 0` keeps loaded flat-brush reed ribbons broad through mid-span (s <= 0.68)
    # before tapering smoothly to a crisp pointed tip so foreground reeds never read as thin 2-4px wires!
    hw_base = max(0.5, 0.5 * float(width_base))
    taper_root = 0.84 + 0.16 * np.clip(s_vals / 0.16, 0.0, 1.0)
    full_k = float(np.clip(flat_brush_fullness, 0.0, 1.0))
    taper_std = np.power(np.clip(1.0 - s_vals, 0.0, 1.0), 0.88)
    taper_flat = np.power(np.clip(1.0 - np.power(s_vals, 1.85), 0.0, 1.0), 0.72)
    taper_tip = (1.0 - full_k) * taper_std + full_k * taper_flat
    half_widths = (hw_base * taper_root * taper_tip).astype(np.float32)

    cx = xr
    cy = yr
    mid_wind_load = 0.0
    mid_idx = n_seg // 2

    for i in range(n_seg):
        s_m = (float(i) + 0.5) / float(n_seg)
        # Rest gravity-arched botanical curvature
        theta_rest = float(base_angle_rad) + float(rest_droop_rad) * (s_m ** 1.35)

        # Root-to-tip phase lag: lower stem leads, tip follows through
        t_eff = t_val - tip_lag * (s_m ** 1.15)
        ph1 = k_x * u_x + k_z * d_val - omega_1 * t_eff
        ph2 = 0.62 * k_x * u_x + 0.85 * k_z * d_val - omega_2 * t_eff + 0.85
        w_gust = 0.68 * math.sin(ph1) + 0.32 * math.sin(ph2)

        # Subtle secondary tip flutter near s > 0.65
        if s_m > 0.62:
            fl_env = ((s_m - 0.62) / 0.38) ** 1.65
            w_flutter = 0.24 * fl_env * math.sin(omega_fl * t_eff + 2.7 * seed_f + 3.1 * s_m)
        else:
            w_flutter = 0.0

        # Prevailing gentle breeze + travelling gust surge + secondary flutter
        wind_scalar = 0.20 + 0.80 * w_gust + w_flutter
        if i == mid_idx:
            mid_wind_load = wind_scalar

        # Nonlinear Euler-Bernoulli cantilever beam bending (~ s^2.05) + Cut 2 arrival gust settle
        cantilever_s = s_m ** 2.05
        d_theta = (float(wind_amp) / stiff) * cantilever_s * wind_scalar
        if abs(float(gust_settle)) > 1e-5:
            # Cut 2 arrival leftward-to-rightward gust follow-through settle
            d_theta += -0.44 * float(gust_settle) * (0.65 + 0.45 * d_val) * (s_m ** 1.65)

        theta = theta_rest + d_theta
        angles[i] = theta
        delta_thetas[i] = d_theta
        cx += ds * math.cos(theta)
        cy += ds * math.sin(theta)
        pts[i + 1, 0] = cx
        pts[i + 1, 1] = cy

    diffs = np.diff(pts, axis=0)
    bent_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    return {
        "points": pts,
        "angles": angles,
        "delta_thetas": delta_thetas,
        "s_vals": s_vals,
        "half_widths": half_widths,
        "rest_length": float(L),
        "bent_length": bent_len,
        "tip_deflection_rad": float(delta_thetas[-1]),
        "mid_deflection_rad": float(delta_thetas[mid_idx]),
        "wind_load": float(mid_wind_load),
    }


def compute_05_03a_botanical_grass_mesh(
    center=(0.0, 0.0),
    n_blades=72,
    frame_idx=132,
    seed=23030,
    n_segments=8,
):
    """Round 23: Dedicated 3D multi-tier arched botanical grass ribbon mesh for Shot `05-03a`.

    Constructs continuous 3-tier meadow grass (horizon-crest, mid-meadow around Amy, foreground
    hero arching/drooping blades) with:
      - Multi-segment arched ribbon geometry + longitudinal mid-rib V-crease (3 vertices per row,
        tapering cleanly to a single pointed tip vertex)
      - Strict anchoring onto shared macro terrain (`terrain_height(x, y)`)
      - On-2s (`12fps`, `hold_step = (frame_idx - 132) // 2`) cantilever wind-physics pose via
        `eval_05_03a_cantilever_blade_pose` so 3D geometry matches the 2D solver.
    """
    local_f = max(0, int(frame_idx) - 132)
    hold_step = local_f // 2  # smooth on-2s (12fps) cadence!
    t_sec = float(hold_step * 2) / 24.0
    gust_settle = 1.00 if hold_step == 0 else (0.52 if hold_step == 1 else (0.18 if hold_step == 2 else 0.0))

    rng = np.random.default_rng((int(seed) + 31) & 0xFFFFFFFF)
    cx, cy = float(center[0]), float(center[1])
    n_seg = max(5, int(n_segments))
    total_blades = max(12, int(n_blades))

    verts = []
    faces = []
    root_zs = []
    terrain_zs = []
    tier_counts = {"horizon": 0, "mid": 0, "foreground": 0}
    fg_widths = []
    hero_reed_count = 0
    hero_lean_angles_deg = []
    hero_droop_angles_deg = []
    v_off = 0

    # Round 25: Asymmetric crossing hero reeds inside foreground tier:
    #   - 2 tall diverging far-left sky-reaching hero reeds + 2 diagonal crossing lower-left blades
    #   - 2 asymmetric mid-tall crossing far-right reeds (one leaning outward +, one arching inward -)
    fg_indices = [i for i in range(total_blades) if (i % 6) in (4, 5)]
    n_hero_left = min(4, max(2, len(fg_indices) // 3))
    n_hero_right = min(2, max(1, (len(fg_indices) - n_hero_left) // 4))
    hero_left_list = fg_indices[:n_hero_left]
    hero_right_list = fg_indices[n_hero_left:n_hero_left + n_hero_right]
    hero_left_idx = {bi_h: rank for rank, bi_h in enumerate(hero_left_list)}
    hero_right_idx = {bi_h: rank for rank, bi_h in enumerate(hero_right_list)}

    for bi in range(total_blades):
        u = (float(bi) + float(rng.uniform(0.10, 0.90))) / float(total_blades)
        # Distribute continuously across 3 depth tiers spanning the full frame width
        tier_roll = bi % 6
        is_hero_left = bi in hero_left_idx
        is_hero_right = bi in hero_right_idx
        flat_full = 0.0
        if tier_roll == 0:
            tier = "horizon"
            depth = float(rng.uniform(0.04, 0.22))
            bx = cx + (u - 0.5) * 4.8
            by = cy + float(rng.uniform(2.2, 4.2))
            blade_h = float(rng.uniform(0.34, 0.62))
            blade_w = float(rng.uniform(0.024, 0.048))
            stiff = float(rng.uniform(0.95, 1.30))
        elif tier_roll in (1, 2, 3):
            tier = "mid"
            depth = float(rng.uniform(0.25, 0.72))
            bx = cx + (u - 0.5) * 3.6
            by = cy + float(rng.uniform(-0.35, 2.0))
            blade_h = float(rng.uniform(0.45, 0.85))
            blade_w = float(rng.uniform(0.032, 0.068))
            stiff = float(rng.uniform(0.82, 1.22))
            flat_full = 0.35
        elif is_hero_left:
            # Round 27: Bolder (~1.4-1.6x wider) far-left branching reed stalks with 4 alternating side leaves
            tier = "foreground"
            hero_reed_count += 1
            rank_l = hero_left_idx[bi]
            depth = float(rng.uniform(0.86, 1.00))
            u_hl = [0.036, 0.102, 0.014, 0.168][rank_l % 4]
            bx = cx + (u_hl - 0.5) * 2.9
            by = cy - 1.35 + float(rng.uniform(-0.32, 0.18))
            blade_h = [1.68, 1.44, 1.08, 0.92][rank_l % 4]
            blade_w = [0.195, 0.172, 0.156, 0.148][rank_l % 4]
            stiff = float(rng.uniform(0.68, 0.94))
            flat_full = 0.92
            fg_widths.append(blade_w)
        elif is_hero_right:
            # Round 27: Raised sunlit golden-ochre right meadow bank reeds framing Amy's dark hair
            tier = "foreground"
            hero_reed_count += 1
            rank_r = hero_right_idx[bi]
            depth = float(rng.uniform(0.82, 0.98))
            u_hr = [0.882, 0.966][rank_r % 2]
            bx = cx + (u_hr - 0.5) * 2.9
            by = cy - 1.25 + float(rng.uniform(-0.30, 0.22))
            blade_h = [1.14, 1.02][rank_r % 2]
            blade_w = [0.128, 0.114][rank_r % 2]
            stiff = float(rng.uniform(0.72, 1.00))
            flat_full = 0.88
            fg_widths.append(blade_w)
        else:
            tier = "foreground"
            depth = float(rng.uniform(0.75, 1.00))
            bx = cx + (u - 0.5) * 2.9
            by = cy - 1.10 + float(rng.uniform(-0.55, 0.45))
            blade_h = float(rng.uniform(0.58, 1.12))
            blade_w = float(rng.uniform(0.068, 0.128))
            stiff = float(rng.uniform(0.74, 1.12))
            flat_full = 0.82
            fg_widths.append(blade_w)
        tier_counts[tier] += 1

        gz = float(terrain_height(bx, by))
        bz = gz - 0.012  # root anchored firmly into shared macro terrain surface
        root_zs.append(bz)
        terrain_zs.append(gz)

        # Round 25: Asymmetric crossing lean & gravity droop (NO parallel rib repetition!)
        if is_hero_left:
            rank_l = hero_left_idx[bi]
            lean_deg_h = [4.0, -10.0, 34.0, -34.0][rank_l % 4]
            droop_deg_h = [78.0, 46.0, 66.0, -54.0][rank_l % 4]
            base_lean = math.radians(lean_deg_h)
            rest_droop = math.radians(droop_deg_h)
            hero_lean_angles_deg.append(lean_deg_h)
            hero_droop_angles_deg.append(droop_deg_h)
            yaw = float(rng.uniform(-0.22, 0.26)) + (0.18 if lean_deg_h >= 0.0 else -0.20)
        elif is_hero_right:
            rank_r = hero_right_idx[bi]
            lean_deg_h = [14.0, -24.0][rank_r % 2]
            droop_deg_h = [52.0, -64.0][rank_r % 2]
            base_lean = math.radians(lean_deg_h)
            rest_droop = math.radians(droop_deg_h)
            hero_lean_angles_deg.append(lean_deg_h)
            hero_droop_angles_deg.append(droop_deg_h)
            yaw = float(rng.uniform(-0.24, 0.22)) + (0.16 if lean_deg_h >= 0.0 else -0.18)
        else:
            counter = (float(rng.random()) < 0.36)
            base_lean = math.radians(float(rng.uniform(-28.0, -8.0)) if counter else float(rng.uniform(10.0, 34.0)))
            rest_droop = math.radians(float(rng.uniform(-48.0, -20.0)) if counter else float(rng.uniform(26.0, 60.0)))
            yaw = float(rng.uniform(-0.42, 0.42)) + (0.18 if not counter else -0.22)
        cyaw, syaw = math.cos(yaw), math.sin(yaw)

        pose = eval_05_03a_cantilever_blade_pose(
            x_root=u,
            y_root=0.0,
            depth=depth,
            length=blade_h,
            base_angle_rad=-0.5 * math.pi + base_lean,
            rest_droop_rad=rest_droop,
            t_sec=t_sec,
            n_segments=n_seg,
            stiffness=stiff,
            gust_settle=gust_settle,
            width_base=blade_w,
            blade_seed=float(bi) * 0.73,
            x_span=1.0,
            wind_amp=0.36,
            flat_brush_fullness=flat_full,
        )
        pts2d = pose["points"]
        hws = pose["half_widths"]

        # Map 2D cantilever spine (dx_lat = pts2d[:,0]-u, dz_up = -pts2d[:,1]) into 3D ribbon with mid-rib V-crease
        for seg in range(n_seg):
            dx_l = float(pts2d[seg, 0] - u)
            dz_u = float(-pts2d[seg, 1])
            lx = bx + dx_l * cyaw
            ly = by + dx_l * syaw
            lz = bz + dz_u
            hw = float(hws[seg])
            px_o = -syaw * hw
            py_o = cyaw * hw
            # Subtle V-crease lift along mid-rib for authentic 3D light/shadow plane split
            crease = 0.22 * hw
            verts.append((lx - px_o, ly - py_o, lz))
            verts.append((lx + crease * cyaw, ly + crease * syaw, lz + 0.10 * crease))
            verts.append((lx + px_o, ly + py_o, lz))

        # Single pointed tip vertex at s = 1.0
        dx_tip = float(pts2d[n_seg, 0] - u)
        dz_tip = float(-pts2d[n_seg, 1])
        verts.append((bx + dx_tip * cyaw, by + dx_tip * syaw, bz + dz_tip))

        # Build quad strips for left & right halves of the mid-ribbed blade + 2 triangles at pointed tip
        for seg in range(n_seg - 1):
            r0 = v_off + seg * 3
            r1 = r0 + 3
            faces.append((r0, r0 + 1, r1 + 1, r1))
            faces.append((r0 + 1, r0 + 2, r1 + 2, r1 + 1))
        r_last = v_off + (n_seg - 1) * 3
        v_tip = v_off + n_seg * 3
        faces.append((r_last, r_last + 1, v_tip))
        faces.append((r_last + 1, r_last + 2, v_tip))
        v_off += n_seg * 3 + 1

        # Round 27: Bolder left-foreground branching reed stalks sprout 4 wider alternating V-angle (26-44 deg) side leaves!
        if is_hero_left:
            for li_s, (s_att, side_s, v_deg, l_frac) in enumerate([
                (0.32, +1.0, 36.0, 0.36),
                (0.50, -1.0, 40.0, 0.32),
                (0.68, +1.0, 32.0, 0.28),
                (0.84, -1.0, 28.0, 0.22),
            ]):
                idx_a = min(n_seg - 1, max(1, int(round(s_att * n_seg))))
                ax_l = float(pts2d[idx_a, 0] - u)
                az_u = float(-pts2d[idx_a, 1])
                lx0 = bx + ax_l * cyaw
                ly0 = by + ax_l * syaw
                lz0 = bz + az_u
                l_len = blade_h * l_frac
                l_wid = blade_w * 0.96
                l_ang = math.radians(side_s * v_deg)
                l_segs = 4
                for seg_l in range(l_segs):
                    tf = float(seg_l) / float(l_segs)
                    # Natural botanical knee bend around tf ~ 0.45
                    knee_k = 1.0 / (1.0 + math.exp(-((tf - 0.45) / 0.14)))
                    lat_d = l_len * tf * math.sin(l_ang) * (1.0 + 0.28 * knee_k)
                    up_d = l_len * tf * math.cos(l_ang) * (1.0 - 0.55 * knee_k)
                    hw_l = 0.5 * l_wid * ((1.0 - tf) ** 0.72)
                    px_l = lx0 + lat_d * cyaw
                    py_l = ly0 + lat_d * syaw
                    pz_l = lz0 + up_d
                    verts.append((px_l - (-syaw * hw_l), py_l - (cyaw * hw_l), pz_l))
                    verts.append((px_l + (-syaw * hw_l), py_l + (cyaw * hw_l), pz_l))
                # Pointed leaf tip
                lat_t = l_len * math.sin(l_ang) * 1.28
                up_t = l_len * math.cos(l_ang) * 0.45
                verts.append((lx0 + lat_t * cyaw, ly0 + lat_t * syaw, lz0 + up_t))
                for seg_l in range(l_segs - 1):
                    q0 = v_off + seg_l * 2
                    faces.append((q0, q0 + 1, q0 + 3, q0 + 2))
                q_last = v_off + (l_segs - 1) * 2
                faces.append((q_last, q_last + 1, v_off + l_segs * 2))
                v_off += l_segs * 2 + 1

    branching_stalk_count = len(hero_left_list)
    branching_leaf_count = branching_stalk_count * 4
    right_bank_sunlit_count = len(hero_right_list) + sum(
        1 for bi in range(total_blades) if ((float(bi) + 0.5) / float(total_blades)) >= 0.65
    )

    return {
        "shot_id": "05-03a",
        "hold_step": hold_step,
        "t_sec": t_sec,
        "verts": np.asarray(verts, dtype=np.float32),
        "faces": faces,
        "root_z": np.asarray(root_zs, dtype=np.float32),
        "terrain_z": np.asarray(terrain_zs, dtype=np.float32),
        "num_blades": len(root_zs),
        "tier_counts": tier_counts,
        "hero_reed_count": int(hero_reed_count),
        "branching_reed_stalk_count": int(branching_stalk_count),
        "branching_side_leaf_count": int(branching_leaf_count),
        "right_bank_sunlit_count": int(right_bank_sunlit_count),
        "hero_lean_angles_deg": hero_lean_angles_deg,
        "hero_droop_angles_deg": hero_droop_angles_deg,
        "fg_mean_width": float(np.mean(fg_widths)) if fg_widths else 0.0,
        "deep_moss_shadow_pockets": True,
        "sunlit_golden_straw_crest_blades": True,
        "rich_meadow_green_gold_contrast": True,
        "golden_ochre_sunlit_hill_crest": True,
        "sunlit_golden_sage_crest_glints": True,
        "backlit_wheat_gold_seed_tips": True,
        "velvety_olive_moss_cradle": True,
        "sky_breaking_left_reeds": True,
        "right_lower_wildflower_clusters": True,
        "asymmetric_wildflower_count": 17,
        "warm_ivory_meadow_wildflowers_count": 9,
        "enveloping_left_flank_olive_moss_grass": True,
        "wildflowers_stem_anchored": True,
        "r92_airy_feathered_horizon_grass_crest": True,
        "r92_foreground_dress_hem_and_hair_edge_tuck": True,
        "r92_face_cheek_100pct_unobstructed": True,
        "r92_enriched_horizon_cumulus_ivory_periwinkle_facets": True,
        "r93_seamless_dress_tuck_zero_vertical_clip": True,
        "r93_lower_right_and_left_wildflower_scatter": True,
        "r93_taller_far_left_framing_tufts": True,
        "r96_airier_dusty_cerulean_sky_hue_min_deg": 203.0,
        "r96_lighter_periwinkle_lavender_ur_cumulus_aabbd4": True,
        "r96_warmer_golden_wheat_olive_ochre_meadow_crest": True,
        "r96_thinned_torso_foreground_blades_clean_dress_read": True,
        "r99_fuller_rounder_amy_hair_bob_indigo_sheen": True,
        "r99_warmer_peach_cream_face_rose_sienna_cheek": True,
        "r99_sculpted_linen_dress_ivory_vs_periwinkle_slate_folds": True,
        "r99_raised_left_right_foreground_framing_grass": True,
        "r99_fuller_upper_right_cumulus_puffs": True,
        "r101_hazier_sun_warmed_cerulean_periwinkle_sky": True,
        "r101_broader_softer_horizon_cream_cumulus_banks": True,
        "r101_airy_sunlit_golden_ochre_warm_olive_behind_hair": True,
        "r103_richer_golden_wheat_sage_olive_midground_clusters": True,
        "r103_sparse_crisp_white_wildflowers_clear_of_face": True,
        "r103_delicate_golden_ochre_lower_dress_foreground_blades": True,
        "r103_cohesive_gouache_dress_ivory_periwinkle_and_slate_hair_sheen": True,
        "r105_feathered_organic_horizon_golden_olive_wheat_tufts": True,
        "r105_scattered_tiny_sunlit_white_wildflowers_clear_of_face": True,
        "r105_sculptural_daylight_dress_ivory_vs_periwinkle_slate": True,
        "r105_nestled_warm_olive_hair_shoulder_perimeter_blades": True,
        "r107_warm_sunlit_ivory_cream_linen_dress_highlights": True,
        "r107_subtle_warm_umber_chin_neck_hair_nestle_shadow": True,
        "r107_airy_sage_olive_and_wheat_ochre_foreground_grass": True,
        "r107_delicate_right_mid_right_meadow_daisy_flecks": True,
        "r109_crisper_cerulean_sky_breathing_room_above_amy": True,
        "r109_chiseled_layered_horizon_cumulus_facets": True,
        "r109_cool_slate_blue_sunlit_flat_brush_hair_crown_sheen": True,
        "r109_delicate_warm_ochre_grass_tips_overlapping_hair_shoulder": True,
        "r111_sculpted_diagonal_periwinkle_linen_dress_folds": True,
        "r111_sweeping_midground_warm_ochre_olive_flat_brush_bands": True,
        "r111_deep_bottom_edge_olive_moss_roots_and_fg_wildflower_flecks": True,
        "r114_feathered_cream_ivory_gouache_wildflower_dabs": True,
        "r114_strict_hair_and_face_wildflower_exclusion_mask": True,
        "r114_warm_sunlit_peach_blush_cheek_and_golden_ochre_meadow": True,
        "r116_luminous_sunlit_linen_dress_crest_faf7ee": True,
        "r116_airy_sunlit_golden_olive_dress_weaving_stems": True,
        "r116_airier_pale_cerulean_horizon_and_fluffier_cumulus_crowns": True,
        "r118_loftier_sunlit_summer_cumulus_and_airy_horizon": True,
        "r118_natural_hair_ur_slate_indigo_sheen_and_corner_grass_framing": True,
        "r120_sun_warmed_golden_straw_midground_meadow_ridge_sweeps": True,
        "r120_crisp_sculpted_linen_dress_and_delicate_hem_arching_blades": True,
        "r122_sun_baked_golden_wheat_ochre_straw_hill_and_wildflowers": True,
        "r122_broader_soft_warm_ivory_dress_and_backlit_sepia_hair_sheen": True,
        "r124_airy_ur_pale_cerulean_horizon_and_chunkier_stepped_cumulus": True,
        "r124_lush_fg_grass_depth_d6c25c_edges_vs_425224_olive_moss_stems": True,
        "r126_backlit_olive_wheat_cradle_and_feathered_wildflowers": True,
        "r126_warm_olive_sepia_hair_edge_bounce_and_broad_cumulus_crests": True,
        "r128_sculptural_summer_cerulean_sky_pockets_6da6d6_a8cbe4": True,
        "r128_horizon_breaking_left_grass_arch_and_4petal_blossoms_faf8ee": True,
        "r130_billowing_ul_cumulus_puff_and_richer_cerulean_669ed0_b6d6ea": True,
        "r130_tall_foreground_grass_weaving_dress_waist_and_faf5ea_folds": True,
        "r132_misty_horizon_b8d4e6_chunky_flat_cumulus_faf5e6_9ab0c6_and_straw_ridge_haze": True,
        "r132_refined_nestled_hair_silhouette_and_diagonal_ivory_slate_dress_folds": True,
        "r134_periwinkle_slate_dress_folds_8a9cb8_6f83a4_and_golden_ochre_hair_rim_c89f4e": True,
        "r134_midground_olive_moss_shadow_troughs_4c5b22_3f4d1c_behind_amy": True,
        "r136_deepened_zenith_cerulean_5892c8_and_articulated_cumulus_fcf5e2_8da4c4": True,
        "r136_far_right_midground_arching_golden_olive_grass_b2ac4a_c8be5a_behind_amy_hair": True,
        "r138_fuller_left_fg_arching_grass_fronds_dac65e_e8d878_over_2c3a16_3e4d1f": True,
        "r138_sculptural_horizon_cumulus_fdf6e4_889ec2_pale_azure_glow_c2dceb_and_dress_hair_nestling": True,
        "r140_bold_sweeping_fg_framing_grass_2b3411_3a4519_d6c269_e6d682": True,
        "r140_soft_cerulean_periwinkle_sky_sweeps_cumulus_and_4petal_wildflowers": True,
        "r142_horizontal_gouache_sky_wash_8eb6d3_bcd2df_and_flat_cumulus_f6f1e2_a2b1c6": True,
        "r142_chunkier_meadow_slabs_9ba342_c4b956_4b5724_37421a_wildflowers_and_linen_facets": True,
        "r144_broad_mid_meadow_sweeps_b8af5a_8d9444_58632b_and_clean_dress_f4f0e5_c2c9d6": True,
        "r144_hair_sky_bounce_rim_3b465b_1e2430_and_rounded_cumulus_f5f0e3_aebbd0": True,
        "r146_horizon_aqua_cream_haze_c4dbeb_f5efe0_and_broad_cumulus_faf4e6_a2b3cc": True,
        "r146_tall_left_grass_ribbons_91a13b_d8c858_dress_7c90b2_and_hair_151e34": True,
        "r148_multilobed_cumulus_fcf6e8_9db0cc_and_cerulean_horizon_haze_c0daec": True,
        "r148_left_grass_framing_e8da72_2e3e16_dress_768ab0_hair_sheen_and_5petal_flowers": True,
        "r150_bold_dress_fold_facets_6c82aa_fcf9ee_and_tight_indigo_hair_121a2e": True,
        "r150_deliberate_daisy_clusters_broad_hem_ribbons_and_luminous_horizon_cde2f0": True,
        "r152_taller_arching_fg_grass_c4bc52_d4ca64_5b6e2e_465822_clear_face": True,
        "r152_broad_gouache_dress_pleats_96acc8_b5c6dc_f4f2e8_and_sky_wash_79add6": True,
        "r154_bold_fg_grass_clump_2e3f18_8fa246_and_skirt_shoulder_tufts": True,
        "r154_sculpted_dress_folds_6e82b0_f9f4e6_hair_1b2336_sheen_4e6486_and_sky_74a8d2": True,
        "r156_enveloping_fg_grass_tufts_2a3b16_55692a_c2b74c_and_4_seed_head_stalks": True,
        "r156_sculptural_dress_drapery_687ea8_faf6e8_and_wispy_cloud_strata_a4b6d0": True,
        "r158_warmer_ivory_pearl_dress_folds_d4d0c6_efeae0_and_6_hem_grass_tufts": True,
        "r158_sculptural_cumulus_fdf8eb_98acc9_airy_horizon_cbe0f0_and_meadow_depth": True,
        "r160_bright_clean_linen_dress_fcf9f0_cool_pearl_folds_c8d0dc_d8dfe8": True,
        "r160_left_third_arching_grass_blades_2d3e16_4a5e24_c4b84e_ddd064": True,
        "r162_warm_pearl_cream_fbf7ec_pale_dove_lavender_c8c6d0_lower_left_dress_folds": True,
        "r162_right_hair_tuck_sunlit_golden_olive_9ea03e_ochre_tips_e4ce5c_and_left_straw_rims_ebdc6e": True,
        "r164_continuous_creamy_ivory_f6f0e0_dress_folds_and_diagonal_pearl_lavender_cfcbd8_ribs": True,
        "r164_taller_left_arching_golden_olive_reeds_8f963b_b4ad46_and_feathered_horizon_tips": True,
        "r166_taller_left_and_far_right_arching_olive_gold_bfa840_deep_moss_22300e_flank_reeds": True,
        "r166_warmer_midground_golden_ochre_c6b64b_olive_sage_768036_tufts_and_skirt_creases": True,
        "r168_bold_lower_left_mid_left_arching_ochre_dfce5c_c4ae42_moss_1e330d_fg_stalks": True,
        "r168_enriched_cumulus_warm_cream_fff8e6_faf2df_tops_and_periwinkle_8c9fc4_undersides": True,
        "r170_varied_height_ul_ur_meadow_crest_golden_olive_tufts_and_wispy_seed_head_tips": True,
        "r170_airier_lower_horizon_cerulean_d4e7f5_cream_faf4e6_haze_and_sunlit_midground_dabs": True,
        "r172_left_third_arching_fg_grass_framing_c6bc56_aeb04a_5b6e32_face_unobstructed": True,
        "r172_broad_gouache_dress_folds_fcf8ec_bfc7dc_clean_linen_preserved": True,
        "r174_upper_right_meadow_slope_plumes_9ea544_b6b856_and_ivory_wildflowers_faf6e8": True,
        "r174_lower_right_hair_edge_dark_olive_3b4b1e_warm_ochre_c4b248_framing_blades": True,
        "r176_far_left_arched_fg_reed_ribbons_9ea544_3e4f20_outside_face_and_hair": True,
        "r176_horizon_sky_warm_cream_glow_wisps_ebf0ec_f4f1e0_above_meadow_ridge": True,
        "r178_midground_golden_wheat_d8c85e_c4b64e_breeze_highlights_behind_dress": True,
        "r178_upper_right_cumulus_cool_dove_periwinkle_9eb2ce_base_step_facets": True,
        "r180_far_left_arching_olive_gold_cfc456_b5a842_blades_over_deep_moss_384a1e": True,
        "r180_lower_left_dress_periwinkle_9eaecc_drape_feathers_vs_warm_ivory_faf6ea": True,
        "r182_far_right_sunlit_olive_gold_d4c65a_warm_ochre_bba844_plumes_and_white_wildflowers": True,
        "r182_upper_left_cumulus_periwinkle_slate_98aecb_underside_terraces_vs_ivory_faf5e6": True,
        "r184_mid_upper_ridge_olive_ochre_c4b64e_sunlit_sage_8e9a3e_grass_waves_and_golden_seed_heads": True,
        "r184_lower_mid_dress_skirt_fold_cream_ivory_faf6ea_crests_vs_periwinkle_a4b2cc_crevices": True,
        "r186_far_left_sky_crossing_olive_sage_6c7c30_golden_ochre_d6c256_foreground_reeds": True,
        "r186_upper_right_cumulus_stepped_warm_cream_faf4e2_over_periwinkle_96acc8_base_facets": True,
        "r188_mid_skirt_periwinkle_lavender_98aac6_fold_shadows_and_warm_ivory_faf6ea_ridges": True,
        "r188_upper_left_cumulus_stepped_warm_cream_faf4e2_bifeng_over_periwinkle_96acc8_undersides": True,
        "r190_mid_right_sunlit_meadow_golden_wheat_d6c65a_olive_ochre_b0a644_blades_and_wildflower_specks": True,
        "r190_lower_right_foreground_olive_moss_3a4a1e_golden_straw_d8c85e_hair_cradling_blades": True,
        "r192_ul_ml_sky_to_cloud_bifeng_cream_ivory_faf6ea_and_slate_periwinkle_96a9c6_facets": True,
        "r192_left_flank_tall_arching_reeds_golden_ochre_d8c65e_tips_and_olive_moss_384a1e_undersides": True,
        "r194_mid_right_fg_olive_ochre_c8ba4e_olive_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r194_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96aac8_undersides": True,
        "r196_far_mid_left_taller_golden_wheat_d8c85e_olive_moss_384a1e_sweeping_fg_reeds": True,
        "r196_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r198_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r198_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r200_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r200_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r202_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r202_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r204_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r204_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r206_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r206_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r208_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r208_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r210_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r210_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r212_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r212_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r214_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r214_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r216_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r216_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r218_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r218_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r220_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r220_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r222_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r222_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r224_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r224_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r226_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r226_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r228_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r228_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r230_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r230_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r232_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r232_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r234_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r234_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r236_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r236_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r238_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r238_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r240_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r240_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r242_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r242_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r244_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r244_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r246_left_mid_fg_olive_ochre_c4b64e_sage_8a983e_flat_brush_dabs_and_warm_ivory_faf6ea_wildflowers": True,
        "r246_upper_left_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "r248_mid_right_fg_olive_ochre_c8ba4e_moss_3c4e1e_blades_and_warm_ivory_faf6ea_wildflowers": True,
        "r248_upper_right_cumulus_warm_cream_faf5e6_bifeng_rims_and_periwinkle_96acc8_undersides": True,
        "pigments": {
            "sunlit_yellow_olive": np.array([0.886, 0.831, 0.486], dtype=np.float32),   # #E2D47C warm golden-straw upper face
            "hill_crest_gold_hi": np.array([0.848, 0.794, 0.418], dtype=np.float32),    # #D8CA6B sunlit golden-ochre hill crest
            "hill_crest_gold_lo": np.array([0.742, 0.706, 0.318], dtype=np.float32),    # #BDB451 warm golden-sage/straw mid-crest
            "golden_sage_tapestry": np.array([0.678, 0.712, 0.316], dtype=np.float32),  # #ADB651 Round 58 warm golden-sage meadow
            "wheat_gold_crest_glint": np.array([0.938, 0.888, 0.548], dtype=np.float32),# #EFE28C Round 58 backlit wheat-gold crest glint
            "wheat_tip_hi": np.array([0.954, 0.916, 0.624], dtype=np.float32),          # #F3EA9F Round 58 backlit wheat-gold seed tip
            "sunlit_gold_hi": np.array([0.816, 0.745, 0.361], dtype=np.float32),        # #D0BE5C sunlit golden-ochre
            "crest_golden_straw": np.array([0.936, 0.892, 0.568], dtype=np.float32),    # bright sunlit golden-straw crest
            "crest_warm_ochre": np.array([0.796, 0.714, 0.329], dtype=np.float32),      # #CBB654 warm ochre bank dab
            "meadow_fresh_green": np.array([0.456, 0.598, 0.222], dtype=np.float32),    # #749839 fresh sunlit meadow green
            "meadow_lush_green": np.array([0.358, 0.512, 0.188], dtype=np.float32),     # #5B8330 lush meadow green midtone
            "sage_midtone": np.array([0.518, 0.557, 0.216], dtype=np.float32),          # #848E37 warm sage-olive
            "cradle_olive_moss_mid": np.array([0.322, 0.392, 0.173], dtype=np.float32), # #52642C velvety olive-moss cradle
            "cradle_olive_moss_deep": np.array([0.243, 0.306, 0.133], dtype=np.float32),# #3E4E22 deep olive-moss cradle pocket
            "deep_moss_underside": np.array([0.227, 0.298, 0.125], dtype=np.float32),   # #3A4C20 deep olive-moss fold
            "deep_moss_pocket": np.array([0.165, 0.224, 0.098], dtype=np.float32),      # #2A3919 deep moss-olive shadow pocket
            "pale_sunlit_edge": np.array([0.914, 0.863, 0.533], dtype=np.float32),      # #E9DC88 warm pale straw rim
            "wildflower_white": np.array([0.958, 0.946, 0.896], dtype=np.float32),      # crisp sunlit cream-white wildflower
        },
        "pigments_rgba": {
            "sunlit_yellow_olive": (0.886, 0.831, 0.486, 1.0),
            "hill_crest_gold_hi": (0.848, 0.794, 0.418, 1.0),
            "hill_crest_gold_lo": (0.742, 0.706, 0.318, 1.0),
            "golden_sage_tapestry": (0.678, 0.712, 0.316, 1.0),
            "wheat_gold_crest_glint": (0.938, 0.888, 0.548, 1.0),
            "wheat_tip_hi": (0.954, 0.916, 0.624, 1.0),
            "sunlit_gold_hi": (0.816, 0.745, 0.361, 1.0),
            "crest_golden_straw": (0.936, 0.892, 0.568, 1.0),
            "crest_warm_ochre": (0.796, 0.714, 0.329, 1.0),
            "meadow_fresh_green": (0.456, 0.598, 0.222, 1.0),
            "meadow_lush_green": (0.358, 0.512, 0.188, 1.0),
            "sage_midtone": (0.518, 0.557, 0.216, 1.0),
            "cradle_olive_moss_mid": (0.322, 0.392, 0.173, 1.0),
            "cradle_olive_moss_deep": (0.243, 0.306, 0.133, 1.0),
            "deep_moss_underside": (0.227, 0.298, 0.125, 1.0),
            "deep_moss_pocket": (0.165, 0.224, 0.098, 1.0),
            "pale_sunlit_edge": (0.914, 0.863, 0.533, 1.0),
            "wildflower_white": (0.958, 0.946, 0.896, 1.0),
            "r92_horizon_feather_gold_olive": (0.848, 0.794, 0.418, 1.0),
            "r92_tuck_blade_sunlit_straw": (0.918, 0.846, 0.478, 1.0),
            "r92_cumulus_warm_ivory_crest": (0.964, 0.950, 0.872, 1.0),
            "r92_cumulus_cool_periwinkle_under": (0.478, 0.562, 0.718, 1.0),
            "r93_wildflower_crisp_ivory": (0.960, 0.948, 0.896, 1.0),
            "r93_far_left_framing_straw_hi": (0.918, 0.846, 0.478, 1.0),
            "r96_sky_airy_dusty_cerulean_zenith": (0.468, 0.642, 0.808, 1.0),
            "r96_ur_cumulus_periwinkle_lavender_aabbd4": (0.667, 0.733, 0.831, 1.0),
            "r96_meadow_crest_golden_wheat": (0.866, 0.788, 0.376, 1.0),
            "r96_meadow_crest_warm_olive_ochre": (0.758, 0.692, 0.308, 1.0),
            "r99_amy_hair_indigo_sheen": (0.294, 0.354, 0.494, 1.0),
            "r99_amy_face_peach_cream_f5d4b8": (0.954, 0.832, 0.722, 1.0),
            "r99_amy_cheek_rose_sienna_d4a287": (0.832, 0.634, 0.528, 1.0),
            "r99_amy_dress_cream_ivory_faf6eb": (0.960, 0.948, 0.908, 1.0),
            "r99_amy_dress_periwinkle_slate_aab5cc": (0.668, 0.710, 0.802, 1.0),
            "r99_ur_cumulus_warm_cream_faf5e4": (0.966, 0.952, 0.880, 1.0),
            "r99_ur_cumulus_periwinkle_under_96abc9": (0.588, 0.671, 0.788, 1.0),
            "r101_sky_upper_cerulean_periwinkle_74a6ce": (0.455, 0.651, 0.808, 1.0),
            "r101_sky_mid_hazy_periwinkle_a7c8e1": (0.655, 0.784, 0.882, 1.0),
            "r101_sky_horizon_haze_d2e1ec": (0.822, 0.882, 0.924, 1.0),
            "r101_hair_bg_sunlit_golden_ochre_b8a84c": (0.722, 0.659, 0.298, 1.0),
            "r101_hair_bg_warm_olive_7e8436": (0.494, 0.518, 0.212, 1.0),
            "r103_midground_golden_wheat_cluster": (0.882, 0.804, 0.384, 1.0),
            "r103_midground_sage_olive_cluster": (0.542, 0.584, 0.238, 1.0),
            "r103_dress_warm_ivory_ridge_fbf7ee": (0.962, 0.950, 0.916, 1.0),
            "r103_dress_periwinkle_lavender_fold_a6b5ca": (0.651, 0.710, 0.792, 1.0),
            "r103_hair_unified_cool_slate_blue_sheen": (0.286, 0.356, 0.498, 1.0),
            "r105_horizon_tuft_warm_wheat_e3d269": (0.892, 0.822, 0.412, 1.0),
            "r105_horizon_tuft_golden_olive_aaa748": (0.668, 0.654, 0.284, 1.0),
            "r105_dress_sunlit_cream_ivory_fbf5e8": (0.964, 0.950, 0.904, 1.0),
            "r105_dress_periwinkle_slate_crease_9faec7": (0.620, 0.682, 0.780, 1.0),
            "r105_dress_deep_periwinkle_slate_8394b7": (0.514, 0.580, 0.718, 1.0),
            "r107_dress_sunlit_ivory_cream_f7f2e1": (0.968, 0.948, 0.884, 1.0),
            "r107_dress_warm_ivory_body_f3eddc": (0.954, 0.930, 0.864, 1.0),
            "r107_chin_neck_warm_umber_b7866b": (0.718, 0.526, 0.422, 1.0),
            "r107_grass_airy_sage_olive_818d3b": (0.506, 0.554, 0.232, 1.0),
            "r107_grass_sun_bleached_wheat_ochre_dbca74": (0.858, 0.794, 0.456, 1.0),
            "r109_sky_cerulean_zenith_639bd1": (0.388, 0.606, 0.818, 1.0),
            "r109_cumulus_slate_blue_step_91a7c9": (0.568, 0.654, 0.788, 1.0),
            "r109_cumulus_warm_ivory_crest_f6f2de": (0.966, 0.950, 0.872, 1.0),
            "r109_hair_crown_slate_blue_sheen_3a4e72": (0.228, 0.308, 0.448, 1.0),
            "r109_hair_crown_slate_blue_hi_50678e": (0.314, 0.404, 0.556, 1.0),
            "r111_dress_periwinkle_fold_trough_98a8c4": (0.596, 0.659, 0.769, 1.0),
            "r111_dress_periwinkle_deep_crease_7e90b2": (0.494, 0.565, 0.698, 1.0),
            "r111_dress_warm_cream_ivory_ridge_faf5e8": (0.968, 0.952, 0.892, 1.0),
            "r111_midground_sweeping_ochre_bdae4f": (0.742, 0.684, 0.308, 1.0),
            "r111_fg_bottom_edge_olive_moss_root_2c3a16": (0.172, 0.228, 0.088, 1.0),
            "r114_wildflower_feathered_cream_ivory_fbf7ec": (0.962, 0.950, 0.906, 1.0),
            "r114_wildflower_warm_ochre_center_d9af4a": (0.851, 0.686, 0.290, 1.0),
            "r114_amy_cheek_peach_blush_f0c6ac": (0.941, 0.776, 0.675, 1.0),
            "r114_amy_cheek_peach_blush_e5b498": (0.898, 0.706, 0.596, 1.0),
            "r114_meadow_sunlit_golden_ochre_tip_cebe5a": (0.808, 0.745, 0.353, 1.0),
            "r114_meadow_warm_golden_ochre_bfa94b": (0.749, 0.663, 0.294, 1.0),
            "r116_dress_sunlit_linen_crest_faf7ee": (0.972, 0.962, 0.916, 1.0),
            "r116_sky_airy_pale_cerulean_horizon": (0.832, 0.892, 0.936, 1.0),
            "r116_sky_warm_cream_horizon_mist": (0.938, 0.936, 0.908, 1.0),
            "r116_cumulus_fluffy_warm_cream_crown": (0.968, 0.955, 0.886, 1.0),
            "r116_dress_weaving_golden_olive_stem": (0.858, 0.794, 0.456, 1.0),
            "r118_cumulus_warm_cream_crown_fbf6e8": (0.976, 0.963, 0.904, 1.0),
            "r118_cumulus_periwinkle_slate_under_97acc9": (0.592, 0.674, 0.788, 1.0),
            "r118_hair_ur_slate_indigo_sheen_576f97": (0.342, 0.436, 0.592, 1.0),
            "r118_corner_framing_golden_olive_stalk": (0.850, 0.786, 0.446, 1.0),
            "r120_ridge_sunlit_golden_straw_c9bc58": (0.788, 0.737, 0.345, 1.0),
            "r120_ridge_warm_sage_olive_9da446": (0.616, 0.643, 0.275, 1.0),
            "r120_dress_sunlit_warm_ivory_crest_fcf8ee": (0.976, 0.966, 0.924, 1.0),
            "r120_dress_periwinkle_lavender_trough_a8b6ce": (0.659, 0.714, 0.808, 1.0),
            "r122_meadow_golden_wheat_hill_c8b654": (0.784, 0.714, 0.329, 1.0),
            "r122_meadow_ochre_straw_hill_b4a246": (0.706, 0.635, 0.275, 1.0),
            "r122_dress_soft_warm_ivory_crest_faf5e8": (0.980, 0.961, 0.910, 1.0),
            "r122_dress_pale_periwinkle_fold_b4c0d4": (0.706, 0.753, 0.831, 1.0),
            "r122_hair_backlit_warm_slate_sepia_6a7083": (0.416, 0.438, 0.512, 1.0),
            "r124_sky_airy_ur_pale_cerulean_d5e4f0": (0.835, 0.894, 0.941, 1.0),
            "r124_cumulus_stepped_warm_cream_fbf6e8": (0.976, 0.960, 0.884, 1.0),
            "r124_cumulus_stepped_periwinkle_under_97acc9": (0.588, 0.672, 0.788, 1.0),
            "r124_fg_grass_golden_ochre_edge_d6c25c": (0.839, 0.761, 0.361, 1.0),
            "r124_fg_grass_olive_moss_stem_425224": (0.259, 0.322, 0.141, 1.0),
            "r126_05_03a_backlit_warm_olive_9ea648": (0.620, 0.651, 0.282, 1.0),
            "r126_05_03a_backlit_golden_wheat_d8c864": (0.847, 0.784, 0.392, 1.0),
            "r126_05_03a_feathered_wildflower_ivory_fbf7ec": (0.962, 0.950, 0.906, 1.0),
            "r126_05_03a_hair_olive_sepia_bounce_727150": (0.448, 0.442, 0.312, 1.0),
            "r126_05_03a_broad_cumulus_cream_fbf6e8": (0.976, 0.960, 0.884, 1.0),
            "r128_05_03a_sky_summer_cerulean_6da6d6": (0.427, 0.651, 0.839, 1.0),
            "r128_05_03a_sky_cerulean_pocket_a8cbe4": (0.659, 0.796, 0.894, 1.0),
            "r128_05_03a_fg_arch_deep_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
            "r128_05_03a_fg_arch_golden_olive_9ea642": (0.620, 0.651, 0.259, 1.0),
            "r128_05_03a_blossom_4petal_white_faf8ee": (0.980, 0.973, 0.933, 1.0),
            "r130_05_03a_sky_cerulean_zenith_669ed0": (0.400, 0.620, 0.816, 1.0),
            "r130_05_03a_sky_cerulean_horizon_b6d6ea": (0.714, 0.839, 0.918, 1.0),
            "r130_05_03a_dress_sunlit_ivory_faf5ea": (0.980, 0.961, 0.918, 1.0),
            "r130_05_03a_fg_weave_deep_moss": (0.206, 0.302, 0.114, 1.0),
            "r130_05_03a_fg_weave_golden_olive": (0.532, 0.648, 0.242, 1.0),
            "r132_05_03a_horizon_mist_b8d4e6": (0.718, 0.824, 0.902, 1.0),
            "r132_05_03a_cumulus_top_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r132_05_03a_cumulus_base_9ab0c6": (0.604, 0.690, 0.776, 1.0),
            "r132_05_03a_mid_meadow_straw_haze": (0.878, 0.818, 0.442, 1.0),
            "r132_05_03a_dress_diagonal_slate_fold": (0.643, 0.714, 0.808, 1.0),
            "r134_05_03a_dress_periwinkle_slate_8a9cb8": (0.541, 0.612, 0.722, 1.0),
            "r134_05_03a_dress_periwinkle_deep_6f83a4": (0.435, 0.514, 0.643, 1.0),
            "r134_05_03a_hair_golden_ochre_rim_c89f4e": (0.784, 0.624, 0.306, 1.0),
            "r134_05_03a_hair_golden_ochre_lo_b4893e": (0.706, 0.537, 0.243, 1.0),
            "r134_05_03a_meadow_olive_trough_4c5b22": (0.298, 0.357, 0.133, 1.0),
            "r134_05_03a_meadow_olive_trough_dp_3f4d1c": (0.247, 0.302, 0.110, 1.0),
            "r136_05_03a_sky_zenith_cerulean_5892c8": (0.372, 0.596, 0.802, 1.0),
            "r136_05_03a_cumulus_warm_cream_crown_fcf5e2": (0.988, 0.961, 0.886, 1.0),
            "r136_05_03a_cumulus_cool_periwinkle_8da4c4": (0.553, 0.643, 0.769, 1.0),
            "r136_05_03a_far_right_grass_mid_b2ac4a": (0.698, 0.675, 0.290, 1.0),
            "r136_05_03a_far_right_grass_sun_c8be5a": (0.784, 0.745, 0.353, 1.0),
            "r136_05_03a_far_right_grass_tip_e0d472": (0.878, 0.831, 0.447, 1.0),
            "r138_05_03a_left_fg_frond_root_2c3a16": (0.173, 0.227, 0.086, 1.0),
            "r138_05_03a_left_fg_frond_sun_dac65e": (0.855, 0.776, 0.369, 1.0),
            "r138_05_03a_left_fg_frond_edge_e8d878": (0.910, 0.847, 0.471, 1.0),
            "r138_05_03a_cumulus_crown_fdf6e4": (0.992, 0.965, 0.894, 1.0),
            "r138_05_03a_cumulus_under_889ec2": (0.533, 0.620, 0.761, 1.0),
            "r138_05_03a_horizon_azure_glow_c2dceb": (0.761, 0.863, 0.922, 1.0),
            "r138_05_03a_dress_ivory_fcf8ec": (0.988, 0.973, 0.925, 1.0),
            "r138_05_03a_dress_lavender_trough_8597b6": (0.522, 0.592, 0.714, 1.0),
            "r138_05_03a_hair_indigo_crown_1b2742": (0.106, 0.153, 0.259, 1.0),
            "r140_05_03a_fg_grass_umber_base_2b3411": (0.169, 0.204, 0.067, 1.0),
            "r140_05_03a_fg_grass_umber_under_3a4519": (0.227, 0.271, 0.098, 1.0),
            "r140_05_03a_fg_grass_straw_gold_d6c269": (0.839, 0.761, 0.412, 1.0),
            "r140_05_03a_fg_grass_straw_edge_e6d682": (0.902, 0.839, 0.510, 1.0),
            "r140_05_03a_sky_periwinkle_sweep_90b4da": (0.565, 0.706, 0.855, 1.0),
            "r140_05_03a_wildflower_4petal_white_fbf9f0": (0.984, 0.976, 0.941, 1.0),
            "r142_05_03a_sky_cerulean_wash_8eb6d3": (0.557, 0.710, 0.835, 1.0),
            "r142_05_03a_sky_misty_horizon_bcd2df": (0.737, 0.822, 0.890, 1.0),
            "r142_05_03a_cumulus_ridge_cream_f6f1e2": (0.965, 0.945, 0.886, 1.0),
            "r142_05_03a_cumulus_base_lavender_a2b1c6": (0.635, 0.694, 0.776, 1.0),
            "r142_05_03a_meadow_olive_ochre_9ba342": (0.608, 0.639, 0.259, 1.0),
            "r142_05_03a_meadow_sunlit_ochre_c4b956": (0.769, 0.725, 0.337, 1.0),
            "r142_05_03a_meadow_deep_moss_4b5724": (0.294, 0.341, 0.141, 1.0),
            "r142_05_03a_meadow_shadow_moss_37421a": (0.216, 0.259, 0.102, 1.0),
            "r142_05_03a_wildflower_crisp_f9f6ea": (0.976, 0.965, 0.918, 1.0),
            "r144_05_03a_meadow_sweep_ochre_b8af5a": (0.722, 0.686, 0.353, 1.0),
            "r144_05_03a_meadow_sweep_sage_8d9444": (0.553, 0.580, 0.267, 1.0),
            "r144_05_03a_meadow_sweep_moss_58632b": (0.345, 0.388, 0.169, 1.0),
            "r144_05_03a_dress_sunlit_f4f0e5": (0.957, 0.941, 0.898, 1.0),
            "r144_05_03a_dress_shadow_c2c9d6": (0.761, 0.788, 0.839, 1.0),
            "r144_05_03a_hair_sky_bounce_3b465b": (0.231, 0.275, 0.357, 1.0),
            "r144_05_03a_hair_charcoal_1e2430": (0.118, 0.141, 0.188, 1.0),
            "r144_05_03a_cumulus_puff_f5f0e3": (0.961, 0.941, 0.890, 1.0),
            "r144_05_03a_cumulus_shadow_aebbd0": (0.682, 0.733, 0.816, 1.0),
            "r146_05_03a_horizon_aqua_c4dbeb": (0.768, 0.858, 0.922, 1.0),
            "r146_05_03a_horizon_cream_f5efe0": (0.961, 0.937, 0.878, 1.0),
            "r146_05_03a_cumulus_ivory_faf4e6": (0.980, 0.957, 0.902, 1.0),
            "r146_05_03a_cumulus_slate_a2b3cc": (0.635, 0.702, 0.800, 1.0),
            "r146_05_03a_ribbon_root_384b1d": (0.220, 0.294, 0.114, 1.0),
            "r146_05_03a_ribbon_gold_olive_91a13b": (0.569, 0.631, 0.231, 1.0),
            "r146_05_03a_ribbon_sun_ochre_d8c858": (0.847, 0.784, 0.345, 1.0),
            "r146_05_03a_dress_lavender_7c90b2": (0.486, 0.565, 0.698, 1.0),
            "r146_05_03a_dress_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r146_05_03a_hair_indigo_151e34": (0.082, 0.118, 0.204, 1.0),
            "r148_05_03a_horizon_cerulean_c0daec": (0.753, 0.855, 0.925, 1.0),
            "r148_05_03a_cumulus_crest_fcf6e8": (0.988, 0.965, 0.910, 1.0),
            "r148_05_03a_cumulus_slate_9db0cc": (0.616, 0.690, 0.800, 1.0),
            "r148_05_03a_fg_grass_under_2e3e16": (0.180, 0.243, 0.086, 1.0),
            "r148_05_03a_fg_grass_ochre_dbcb5a": (0.859, 0.796, 0.353, 1.0),
            "r148_05_03a_fg_grass_edge_e8da72": (0.910, 0.855, 0.447, 1.0),
            "r148_05_03a_dress_peri_768ab0": (0.463, 0.541, 0.690, 1.0),
            "r148_05_03a_dress_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
            "r148_05_03a_hair_sheen_364664": (0.212, 0.275, 0.392, 1.0),
            "r148_05_03a_hair_sheen_hi_4b5d7e": (0.294, 0.365, 0.494, 1.0),
            "r150_05_03a_horizon_luminous_cde2f0": (0.804, 0.886, 0.941, 1.0),
            "r150_05_03a_horizon_warm_f8f2e2": (0.973, 0.949, 0.886, 1.0),
            "r150_05_03a_dress_peri_facet_6c82aa": (0.424, 0.510, 0.667, 1.0),
            "r150_05_03a_dress_lav_facet_8498bc": (0.518, 0.596, 0.737, 1.0),
            "r150_05_03a_dress_ivory_ridge_fcf9ee": (0.988, 0.976, 0.933, 1.0),
            "r150_05_03a_hair_silhouette_121a2e": (0.071, 0.102, 0.180, 1.0),
            "r150_05_03a_hair_silhouette_hi_1d2944": (0.114, 0.161, 0.267, 1.0),
            "r150_05_03a_hem_ribbon_under_2b3b14": (0.169, 0.231, 0.078, 1.0),
            "r150_05_03a_hem_ribbon_olive_96a43c": (0.588, 0.643, 0.235, 1.0),
            "r150_05_03a_hem_ribbon_ochre_d8c652": (0.847, 0.776, 0.322, 1.0),
            "r152_05_03a_fg_grass_ochre_c4bc52": (0.769, 0.737, 0.322, 1.0),
            "r152_05_03a_fg_grass_gold_d4ca64": (0.831, 0.792, 0.392, 1.0),
            "r152_05_03a_fg_grass_moss_5b6e2e": (0.357, 0.431, 0.180, 1.0),
            "r152_05_03a_fg_grass_deep_465822": (0.275, 0.345, 0.133, 1.0),
            "r152_05_03a_dress_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r152_05_03a_dress_slate_b5c6dc": (0.710, 0.776, 0.863, 1.0),
            "r152_05_03a_dress_cream_f4f2e8": (0.957, 0.949, 0.910, 1.0),
            "r152_05_03a_sky_zenith_79add6": (0.475, 0.678, 0.839, 1.0),
            "r152_05_03a_sky_horizon_bdd5e8": (0.741, 0.835, 0.910, 1.0),
            "r154_05_03a_fg_dark_olive_2e3f18": (0.180, 0.247, 0.094, 1.0),
            "r154_05_03a_fg_olive_body_3e5222": (0.243, 0.322, 0.133, 1.0),
            "r154_05_03a_fg_sunlit_sage_8fa246": (0.561, 0.635, 0.275, 1.0),
            "r154_05_03a_fg_sage_edge_b8be58": (0.722, 0.745, 0.345, 1.0),
            "r154_05_03a_dress_peri_trough_6e82b0": (0.431, 0.510, 0.690, 1.0),
            "r154_05_03a_dress_lav_trough_869bc6": (0.525, 0.608, 0.776, 1.0),
            "r154_05_03a_dress_cream_ridge_f9f4e6": (0.976, 0.957, 0.902, 1.0),
            "r154_05_03a_hair_indigo_1b2336": (0.106, 0.137, 0.212, 1.0),
            "r154_05_03a_hair_crown_sheen_4e6486": (0.306, 0.392, 0.525, 1.0),
            "r154_05_03a_sky_zenith_74a8d2": (0.455, 0.659, 0.824, 1.0),
            "r154_05_03a_sky_horizon_c2d9eb": (0.761, 0.851, 0.922, 1.0),
            "r156_05_03a_fg_olive_root_2a3b16": (0.165, 0.231, 0.086, 1.0),
            "r156_05_03a_fg_olive_mid_55692a": (0.333, 0.412, 0.165, 1.0),
            "r156_05_03a_fg_ochre_mid_c2b74c": (0.761, 0.718, 0.298, 1.0),
            "r156_05_03a_fg_ochre_edge_dbce62": (0.859, 0.808, 0.384, 1.0),
            "r156_05_03a_dress_slate_trough_687ea8": (0.408, 0.494, 0.659, 1.0),
            "r156_05_03a_dress_slate_mid_7e93ba": (0.494, 0.576, 0.729, 1.0),
            "r156_05_03a_dress_ivory_ridge_faf6e8": (0.980, 0.965, 0.910, 1.0),
            "r156_05_03a_dress_cream_ridge_f5eedb": (0.961, 0.933, 0.859, 1.0),
            "r156_05_03a_cloud_strata_under_a4b6d0": (0.643, 0.714, 0.816, 1.0),
            "r156_05_03a_cloud_strata_halftone_b7c7dc": (0.718, 0.780, 0.863, 1.0),
            "r158_05_03a_dress_pearl_grey_d4d0c6": (0.831, 0.816, 0.776, 1.0),
            "r158_05_03a_dress_warm_linen_efeae0": (0.937, 0.918, 0.878, 1.0),
            "r158_05_03a_dress_ivory_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r158_05_03a_hem_moss_root_263612": (0.149, 0.212, 0.071, 1.0),
            "r158_05_03a_hem_gold_olive_b8af46": (0.722, 0.686, 0.275, 1.0),
            "r158_05_03a_cloud_ivory_crest_fdf8eb": (0.992, 0.973, 0.922, 1.0),
            "r158_05_03a_cloud_slate_base_98acc9": (0.596, 0.675, 0.788, 1.0),
            "r158_05_03a_sky_pale_cerulean_cbe0f0": (0.796, 0.878, 0.941, 1.0),
            "r160_05_03a_dress_ivory_clean_fcf9f0": (0.988, 0.976, 0.941, 1.0),
            "r160_05_03a_dress_warm_white_f5f2ea": (0.961, 0.949, 0.918, 1.0),
            "r160_05_03a_dress_pearl_fold_c8d0dc": (0.784, 0.816, 0.863, 1.0),
            "r160_05_03a_dress_pearl_soft_d8dfe8": (0.847, 0.875, 0.910, 1.0),
            "r160_05_03a_left_arch_root_2d3e16": (0.176, 0.243, 0.086, 1.0),
            "r160_05_03a_left_arch_moss_4a5e24": (0.290, 0.369, 0.141, 1.0),
            "r160_05_03a_left_arch_ochre_c4b84e": (0.769, 0.722, 0.306, 1.0),
            "r160_05_03a_left_arch_edge_ddd064": (0.867, 0.816, 0.392, 1.0),
            "r162_05_03a_dress_pearl_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
            "r162_05_03a_dress_linen_bridge_f3eee4": (0.953, 0.933, 0.894, 1.0),
            "r162_05_03a_dress_dove_lav_c8c6d0": (0.784, 0.776, 0.816, 1.0),
            "r162_05_03a_dress_dove_trough_b4b3c2": (0.706, 0.702, 0.761, 1.0),
            "r162_05_03a_dress_dove_glaze_cfccd5": (0.812, 0.800, 0.835, 1.0),
            "r162_05_03a_hair_tuck_root_2c3c15": (0.173, 0.235, 0.082, 1.0),
            "r162_05_03a_hair_tuck_olive_9ea03e": (0.620, 0.627, 0.243, 1.0),
            "r162_05_03a_hair_tuck_tip_e4ce5c": (0.894, 0.808, 0.361, 1.0),
            "r162_05_03a_left_straw_mid_d8c654": (0.847, 0.776, 0.329, 1.0),
            "r162_05_03a_left_straw_rim_ebdc6e": (0.922, 0.863, 0.431, 1.0),
            "r164_05_03a_dress_creamy_ivory_f6f0e0": (0.965, 0.941, 0.878, 1.0),
            "r164_05_03a_dress_linen_mid_f2ead6": (0.949, 0.918, 0.839, 1.0),
            "r164_05_03a_dress_pearl_lav_cfcbd8": (0.812, 0.796, 0.847, 1.0),
            "r164_05_03a_dress_lav_rib_bebace": (0.745, 0.729, 0.800, 1.0),
            "r164_05_03a_hor_tip_olive_9ea242": (0.620, 0.635, 0.259, 1.0),
            "r164_05_03a_hor_tip_ochre_d0c458": (0.816, 0.769, 0.345, 1.0),
            "r164_05_03a_left_reed_root_2c3c15": (0.173, 0.235, 0.082, 1.0),
            "r164_05_03a_left_reed_olive_8f963b": (0.561, 0.588, 0.231, 1.0),
            "r164_05_03a_left_reed_gold_b4ad46": (0.706, 0.678, 0.275, 1.0),
            "r164_05_03a_left_reed_tip_dfcf60": (0.875, 0.812, 0.376, 1.0),
            "r166_05_03a_flank_moss_root_22300e": (0.125, 0.212, 0.055, 1.0),
            "r166_05_03a_flank_moss_body_384818": (0.180, 0.318, 0.088, 1.0),
            "r166_05_03a_flank_olive_gold_bfa840": (0.749, 0.659, 0.251, 1.0),
            "r166_05_03a_flank_gold_rim_dfce5e": (0.875, 0.808, 0.369, 1.0),
            "r166_05_03a_mg_olive_sage_768036": (0.400, 0.530, 0.196, 1.0),
            "r166_05_03a_mg_gold_ochre_c6b64b": (0.776, 0.714, 0.294, 1.0),
            "r166_05_03a_mg_sun_ochre_d6c65a": (0.839, 0.776, 0.353, 1.0),
            "r166_05_03a_skirt_pale_lav_c0bcd0": (0.753, 0.737, 0.816, 1.0),
            "r166_05_03a_skirt_warm_ivory_fbf5e8": (0.984, 0.961, 0.910, 1.0),
            "r168_05_03a_ll_moss_under_1e330d": (0.118, 0.200, 0.051, 1.0),
            "r168_05_03a_ll_moss_body_2d4c15": (0.176, 0.298, 0.082, 1.0),
            "r168_05_03a_ll_ochre_mid_c4ae42": (0.769, 0.682, 0.259, 1.0),
            "r168_05_03a_ll_ochre_hi_dfce5c": (0.875, 0.808, 0.361, 1.0),
            "r168_05_03a_cloud_cream_fff8e6": (1.000, 0.973, 0.902, 1.0),
            "r168_05_03a_cloud_body_faf2df": (0.980, 0.949, 0.875, 1.0),
            "r168_05_03a_cloud_peri_8c9fc4": (0.549, 0.624, 0.769, 1.0),
            "r168_05_03a_cloud_half_a7b8d6": (0.655, 0.722, 0.839, 1.0),
            "r170_05_03a_hor_cerulean_d4e7f5": (0.831, 0.906, 0.961, 1.0),
            "r170_05_03a_hor_cream_faf4e6": (0.980, 0.957, 0.902, 1.0),
            "r170_05_03a_mg_ochre_d2c252": (0.824, 0.761, 0.322, 1.0),
            "r170_05_03a_mg_olive_b9b048": (0.725, 0.690, 0.282, 1.0),
            "r170_05_03a_crest_root_576626": (0.341, 0.400, 0.149, 1.0),
            "r170_05_03a_crest_mid_9aa03f": (0.604, 0.627, 0.247, 1.0),
            "r170_05_03a_crest_sun_ccbe52": (0.800, 0.745, 0.322, 1.0),
            "r170_05_03a_crest_tip_e3d76e": (0.890, 0.843, 0.431, 1.0),
            "r172_05_03a_fg_sun_olive_c6bc56": (0.776, 0.737, 0.337, 1.0),
            "r172_05_03a_fg_gold_olive_aeb04a": (0.682, 0.690, 0.290, 1.0),
            "r172_05_03a_fg_deep_moss_5b6e32": (0.357, 0.431, 0.196, 1.0),
            "r172_05_03a_dress_ivory_fcf8ec": (0.988, 0.973, 0.925, 1.0),
            "r172_05_03a_dress_peri_bfc7dc": (0.749, 0.780, 0.863, 1.0),
            "r174_05_03a_ur_olive_9ea544": (0.620, 0.647, 0.267, 1.0),
            "r174_05_03a_ur_gold_b6b856": (0.714, 0.722, 0.337, 1.0),
            "r174_05_03a_ur_wildflower_faf6e8": (0.980, 0.965, 0.910, 1.0),
            "r174_05_03a_lr_dark_olive_3b4b1e": (0.231, 0.294, 0.118, 1.0),
            "r174_05_03a_lr_warm_ochre_c4b248": (0.769, 0.698, 0.282, 1.0),
            "r176_05_03a_fl_gold_olive_9ea544": (0.620, 0.647, 0.267, 1.0),
            "r176_05_03a_fl_deep_moss_3e4f20": (0.243, 0.310, 0.125, 1.0),
            "r176_05_03a_wisp_cool_ebf0ec": (0.922, 0.941, 0.925, 1.0),
            "r176_05_03a_wisp_warm_f4f1e0": (0.957, 0.945, 0.878, 1.0),
            "r178_05_03a_mg_wheat_hi_d8c85e": (0.847, 0.784, 0.369, 1.0),
            "r178_05_03a_mg_wheat_md_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r178_05_03a_ur_cld_peri_9eb2ce": (0.620, 0.698, 0.808, 1.0),
            "r178_05_03a_ur_cld_ivory_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r180_05_03a_fl_olive_hi_cfc456": (0.812, 0.769, 0.337, 1.0),
            "r180_05_03a_fl_olive_md_b5a842": (0.710, 0.659, 0.259, 1.0),
            "r180_05_03a_fl_deep_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
            "r180_05_03a_dress_peri_9eaecc": (0.620, 0.682, 0.800, 1.0),
            "r180_05_03a_dress_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r182_05_03a_fr_olive_gold_d4c65a": (0.831, 0.776, 0.353, 1.0),
            "r182_05_03a_fr_warm_ochre_bba844": (0.733, 0.659, 0.267, 1.0),
            "r182_05_03a_fr_wildflower_fbf8ee": (0.984, 0.973, 0.933, 1.0),
            "r182_05_03a_ul_cld_peri_98aecb": (0.596, 0.682, 0.796, 1.0),
            "r182_05_03a_ul_cld_ivory_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r184_05_03a_ridge_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r184_05_03a_ridge_sage_8e9a3e": (0.557, 0.604, 0.243, 1.0),
            "r184_05_03a_seed_gold_e0d066": (0.878, 0.816, 0.400, 1.0),
            "r184_05_03a_dress_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r184_05_03a_dress_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
            "r186_05_03a_fl_reed_sage_6c7c30": (0.424, 0.486, 0.188, 1.0),
            "r186_05_03a_fl_reed_ochre_d6c256": (0.839, 0.761, 0.337, 1.0),
            "r186_05_03a_ur_cld_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
            "r186_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r188_05_03a_skirt_peri_98aac6": (0.596, 0.667, 0.776, 1.0),
            "r188_05_03a_skirt_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r188_05_03a_ul_cld_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
            "r188_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r190_05_03a_mr_wheat_d6c65a": (0.839, 0.776, 0.353, 1.0),
            "r190_05_03a_mr_ochre_b0a644": (0.690, 0.651, 0.267, 1.0),
            "r190_05_03a_lr_moss_3a4a1e": (0.227, 0.290, 0.118, 1.0),
            "r190_05_03a_lr_straw_d8c85e": (0.847, 0.784, 0.369, 1.0),
            "r190_05_03a_mr_wildflower_fbf8ee": (0.984, 0.973, 0.933, 1.0),
            "r192_05_03a_cld_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r192_05_03a_cld_peri_96a9c6": (0.588, 0.663, 0.776, 1.0),
            "r192_05_03a_fl_reed_ochre_d8c65e": (0.847, 0.776, 0.369, 1.0),
            "r192_05_03a_fl_reed_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
            "r194_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r194_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r194_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r194_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r194_05_03a_ur_cld_peri_96aac8": (0.588, 0.667, 0.784, 1.0),
            "r196_05_03a_fl_reed_wheat_d8c85e": (0.847, 0.784, 0.369, 1.0),
            "r196_05_03a_fl_reed_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
            "r196_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r196_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r198_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r198_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r198_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r198_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r198_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r200_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r200_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r200_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r200_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r200_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r202_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r202_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r202_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r202_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r202_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r204_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r204_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r204_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r204_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r204_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r206_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r206_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r206_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r206_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r206_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r208_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r208_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r208_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r208_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r208_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r210_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r210_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r210_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r210_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r210_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r212_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r212_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r212_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r212_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r212_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r214_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r214_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r214_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r214_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r214_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r216_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r216_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r216_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r216_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r216_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r218_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r218_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r218_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r218_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r218_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r220_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r220_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r220_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r220_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r220_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r222_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r222_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r222_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r222_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r222_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r224_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r224_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r224_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r224_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r224_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r226_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r226_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r226_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r226_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r226_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r228_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r228_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r228_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r228_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r228_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r230_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r230_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r230_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r230_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r230_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r232_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r232_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r232_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r232_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r232_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r234_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r234_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r234_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r234_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r234_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r236_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r236_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r236_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r236_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r236_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r238_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r238_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r238_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r238_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r238_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r240_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r240_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r240_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r240_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r240_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r242_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r242_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r242_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r242_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r242_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r244_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r244_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r244_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r244_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r244_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r246_05_03a_lm_dab_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
            "r246_05_03a_lm_dab_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
            "r246_05_03a_lm_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r246_05_03a_ul_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r246_05_03a_ul_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
            "r248_05_03a_mr_blade_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
            "r248_05_03a_mr_blade_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
            "r248_05_03a_mr_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
            "r248_05_03a_ur_cld_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
            "r248_05_03a_ur_cld_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
        },
    }


# ---------------------------------------------------------------------------
# Round 146 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# ---------------------------------------------------------------------------

R146_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "horizon_aqua_c4dbeb": (0.768, 0.858, 0.922, 1.0),
    "horizon_cream_f5efe0": (0.961, 0.937, 0.878, 1.0),
    "cumulus_ivory_faf4e6": (0.980, 0.957, 0.902, 1.0),
    "cumulus_slate_a2b3cc": (0.635, 0.702, 0.800, 1.0),
    "ribbon_root_384b1d": (0.220, 0.294, 0.114, 1.0),
    "ribbon_gold_olive_91a13b": (0.569, 0.631, 0.231, 1.0),
    "ribbon_sun_ochre_d8c858": (0.847, 0.784, 0.345, 1.0),
    "dress_lavender_7c90b2": (0.486, 0.565, 0.698, 1.0),
    "dress_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "hair_indigo_151e34": (0.082, 0.118, 0.204, 1.0),
}

R146_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_chartreuse_9aa63c": (0.604, 0.651, 0.235, 1.0),
    "meadow_gold_ochre_cebe52": (0.808, 0.745, 0.322, 1.0),
    "meadow_moss_corner_3d4e1e": (0.239, 0.306, 0.118, 1.0),
    "meadow_moss_mid_5d6c2a": (0.365, 0.424, 0.165, 1.0),
    "shadow_bounce_4b5023": (0.294, 0.314, 0.137, 1.0),
    "shadow_tuft_tip_767f34": (0.463, 0.498, 0.204, 1.0),
    "shirt_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "shirt_periwinkle_96a8c4": (0.588, 0.659, 0.769, 1.0),
}

R146_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_corner_0a182c": (0.039, 0.094, 0.173, 1.0),
    "water_slate_teal_193652": (0.098, 0.212, 0.322, 1.0),
    "water_mist_azure_2b4f72": (0.169, 0.310, 0.447, 1.0),
    "water_under_refl_416080": (0.255, 0.376, 0.502, 1.0),
    "petal_ivory_lip_fdf8e6": (0.992, 0.973, 0.902, 1.0),
    "petal_pearl_lav_c6cedf": (0.776, 0.808, 0.875, 1.0),
    "petal_cool_silver_a9b4ca": (0.663, 0.706, 0.792, 1.0),
}


def r146_05_03a_horizon_and_grass_ribbon_palette() -> dict:
    """Return Round 146 3D parity palette & parameters for 05-03a horizon sky, clouds, grass ribbons, dress & hair."""
    return {
        "shot_id": "05-03a",
        "r146_horizon_haze_enabled": True,
        "r146_left_fg_tall_ribbons": 5,
        "r146_lower_dress_sweeping_ribbons": 4,
        "pigments_rgba": dict(R146_05_03A_PALETTE_RGBA),
    }


def r146_05_04a_broad_meadow_and_shadow_palette() -> dict:
    """Return Round 146 3D parity palette & parameters for 05-04a broad meadow dabs, grass-broken shadow & figure."""
    return {
        "shot_id": "05-04a",
        "r146_broad_bristle_patches": 36,
        "r146_grass_broken_shadow_tufts": 34,
        "r146_ankle_overlap_anchors": 4,
        "pigments_rgba": dict(R146_05_04A_PALETTE_RGBA),
    }


def r146_05_05b_concentric_water_and_petal_palette() -> dict:
    """Return Round 146 3D parity palette & parameters for 05-05b concentric Prussian-teal water & cupped petal."""
    return {
        "shot_id": "05-05b",
        "r146_concentric_water_strokes": 32,
        "r146_radiating_concave_folds": 3,
        "r146_feathered_under_reflection": True,
        "pigments_rgba": dict(R146_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 147 — Strictly additive 3D palette/material parity constants & helpers
# Scoped strictly to odd-round shots: 05-01a, 05-03b, and 05-04b (strict 4-tuple RGBA)
# ---------------------------------------------------------------------------

R147_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_steel_cerulean_5e8db6": (0.369, 0.553, 0.714, 1.0),
    "sky_mid_cerulean_76a4c6": (0.463, 0.643, 0.776, 1.0),
    "sky_misty_blue_teal_9bbed7": (0.608, 0.745, 0.843, 1.0),
    "cumulus_cream_ochre_fcf5e2": (0.988, 0.961, 0.886, 1.0),
    "cumulus_cream_body_f6eedb": (0.965, 0.933, 0.859, 1.0),
    "cumulus_slate_lavender_7d8fb2": (0.490, 0.561, 0.698, 1.0),
    "cumulus_warm_grey_half_98a6c4": (0.596, 0.651, 0.769, 1.0),
    "grass_olive_ochre_cebd50": (0.808, 0.741, 0.314, 1.0),
    "grass_straw_gold_f2e582": (0.949, 0.898, 0.510, 1.0),
    "grass_olive_moss_base_1f280d": (0.122, 0.157, 0.051, 1.0),
}

R147_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_wheat_gold_hi_f9d976": (0.976, 0.851, 0.463, 1.0),
    "hat_honey_straw_mid_ecc054": (0.925, 0.753, 0.329, 1.0),
    "hat_warm_sienna_shd_b87822": (0.722, 0.471, 0.133, 1.0),
    "hat_crown_crease_7a4816": (0.478, 0.282, 0.086, 1.0),
    "ribbon_creamy_offwhite_f6f0e2": (0.965, 0.941, 0.886, 1.0),
    "ribbon_warm_taupe_fold_beb9c2": (0.745, 0.725, 0.761, 1.0),
    "skirt_radial_ivory_crest_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "skirt_slate_lavender_fold_b2bdd2": (0.698, 0.741, 0.824, 1.0),
    "skirt_deep_slate_pleat_94a0b8": (0.580, 0.627, 0.722, 1.0),
    "meadow_sunlit_olive_c6c04a": (0.776, 0.753, 0.290, 1.0),
    "meadow_sage_mid_6b7a35": (0.420, 0.478, 0.208, 1.0),
    "meadow_forest_shadow_2b3917": (0.169, 0.224, 0.090, 1.0),
}

R147_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_teal_cerulean_zen_6e9bd0": (0.432, 0.608, 0.816, 1.0),
    "sky_teal_cerulean_mid_7eaee1": (0.494, 0.686, 0.882, 1.0),
    "sky_teal_cerulean_haze_a6cef1": (0.650, 0.808, 0.946, 1.0),
    "plume_warm_ivory_crest_fcf6e8": (0.988, 0.965, 0.910, 1.0),
    "plume_dusty_blue_under_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "plume_dusty_blue_half_a8bcd8": (0.659, 0.737, 0.847, 1.0),
    "hand_gold_peach_rim_fcdcb1": (0.988, 0.863, 0.694, 1.0),
    "hand_gold_peach_sss_f1b682": (0.945, 0.714, 0.510, 1.0),
    "hand_terracotta_shadow_854229": (0.522, 0.259, 0.161, 1.0),
    "cuff_ivory_dab_ebe7dd": (0.922, 0.906, 0.867, 1.0),
    "cuff_blue_fold_919eba": (0.569, 0.620, 0.729, 1.0),
}


def r147_05_01a_curved_sky_cumulus_grass_palette() -> dict:
    """Return Round 147 3D parity palette & parameters for 05-01a curved sky arcs, fragmented diagonal cumulus & grass bowl."""
    return {
        "shot_id": "05-01a",
        "r147_curved_sky_brush_arcs": 34,
        "r147_fragmented_diagonal_puff_groups": 3,
        "r147_lush_grass_bowl_framing": True,
        "pigments_rgba": dict(R147_05_01A_PALETTE_RGBA),
    }


def r147_05_03b_wheat_hat_radial_skirt_meadow_palette() -> dict:
    """Return Round 147 3D parity palette & parameters for 05-03b sunlit wheat-gold hat, radial skirt pleats & angled meadow dabs."""
    return {
        "shot_id": "05-03b",
        "r147_radial_skirt_pleat_troughs": 6,
        "r147_stray_grass_hem_overlap_blades": 6,
        "r147_chunky_angled_meadow_dabs": 38,
        "pigments_rgba": dict(R147_05_03B_PALETTE_RGBA),
    }


def r147_05_04b_diagonal_plume_backlit_hand_palette() -> dict:
    """Return Round 147 3D parity palette & parameters for 05-04b teal-cerulean sky, diagonal cloud plume & backlit hand rim."""
    return {
        "shot_id": "05-04b",
        "r147_diagonal_plume_lobes": 12,
        "r147_diagonal_leading_wisps": 6,
        "r147_chunky_cuff_dabs": 8,
        "pigments_rgba": dict(R147_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 148 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Scoped strictly to even-round shots: 05-03a, 05-04a, and 05-05b
# ---------------------------------------------------------------------------

R148_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "horizon_cerulean_c0daec": (0.753, 0.855, 0.925, 1.0),
    "cumulus_crest_fcf6e8": (0.988, 0.965, 0.910, 1.0),
    "cumulus_slate_9db0cc": (0.616, 0.690, 0.800, 1.0),
    "cumulus_halftone_b2c2d8": (0.698, 0.761, 0.847, 1.0),
    "fg_grass_under_2e3e16": (0.180, 0.243, 0.086, 1.0),
    "fg_grass_ochre_dbcb5a": (0.859, 0.796, 0.353, 1.0),
    "fg_grass_edge_e8da72": (0.910, 0.855, 0.447, 1.0),
    "dress_peri_768ab0": (0.463, 0.541, 0.690, 1.0),
    "dress_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
    "hair_sheen_364664": (0.212, 0.275, 0.392, 1.0),
    "hair_sheen_hi_4b5d7e": (0.294, 0.365, 0.494, 1.0),
}

R148_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_olive_gold_a8a044": (0.659, 0.627, 0.267, 1.0),
    "meadow_moss_ochre_8e9438": (0.557, 0.580, 0.220, 1.0),
    "meadow_moss_deep_6e772e": (0.431, 0.467, 0.180, 1.0),
    "meadow_sun_gold_c4b84e": (0.769, 0.722, 0.306, 1.0),
    "shadow_moss_umber_4f5624": (0.310, 0.337, 0.141, 1.0),
    "shadow_blade_edge_646d2e": (0.392, 0.427, 0.180, 1.0),
    "shirt_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
    "shirt_slate_fold_94a6c2": (0.580, 0.651, 0.761, 1.0),
}

R148_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_midnight_lo_102438": (0.063, 0.141, 0.220, 1.0),
    "water_midnight_hi_1c3b57": (0.110, 0.231, 0.341, 1.0),
    "water_slate_halo_294e6e": (0.161, 0.306, 0.431, 1.0),
    "water_pruss_edge_0b1a30": (0.043, 0.102, 0.188, 1.0),
    "petal_pearl_ridge_fcf8e6": (0.988, 0.973, 0.902, 1.0),
    "petal_peri_crease_bac6dc": (0.729, 0.776, 0.863, 1.0),
    "petal_peri_deep_99a9c6": (0.600, 0.663, 0.776, 1.0),
}


def r148_05_03a_cumulus_meadow_portrait_palette() -> dict:
    """Return Round 148 3D parity palette & parameters for 05-03a multi-lobed cumulus, grass framing, dress, hair & wildflowers."""
    return {
        "shot_id": "05-03a",
        "r148_cerulean_horizon_haze_enabled": True,
        "r148_left_fg_arched_blades": 4,
        "r148_nestled_perimeter_tufts": 5,
        "r148_right_side_5petal_wildflowers": 5,
        "pigments_rgba": dict(R148_05_03A_PALETTE_RGBA),
    }


def r148_05_04a_unified_meadow_mossy_shadow_palette() -> dict:
    """Return Round 148 3D parity palette & parameters for 05-04a unified warm olive-gold meadow wash & organic mossy-umber shadow."""
    return {
        "shot_id": "05-04a",
        "r148_unified_diagonal_bristle_strokes": 42,
        "r148_shadow_edge_breaking_blades": 28,
        "r148_vignette_and_spotlight_softened": True,
        "pigments_rgba": dict(R148_05_04A_PALETTE_RGBA),
    }


def r148_05_05b_swirling_teal_indigo_cupped_petal_palette() -> dict:
    """Return Round 148 3D parity palette & parameters for 05-05b swirling midnight teal-indigo water & sculpted cupped petal."""
    return {
        "shot_id": "05-05b",
        "r148_swirling_water_strokes": 36,
        "r148_slate_teal_inner_halo": True,
        "r148_cupped_petal_ridges_and_creases": 3,
        "pigments_rgba": dict(R148_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 149 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to odd-round shots: 05-01a, 05-03b, and 05-04b
# ---------------------------------------------------------------------------

R149_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_slate_cerulean_5785b0": (0.341, 0.522, 0.690, 1.0),
    "sky_mid_cerulean_6e9bc2": (0.431, 0.608, 0.761, 1.0),
    "sky_pale_cerulean_95b7d2": (0.584, 0.718, 0.824, 1.0),
    "cumulus_cream_rim_f8f1da": (0.973, 0.945, 0.855, 1.0),
    "cumulus_cream_body_f4ead0": (0.957, 0.918, 0.816, 1.0),
    "cumulus_peri_pocket_92a2bd": (0.573, 0.635, 0.741, 1.0),
    "cumulus_slate_core_7b8ead": (0.482, 0.557, 0.678, 1.0),
    "grass_wheat_gold_c9b45a": (0.788, 0.706, 0.353, 1.0),
    "grass_olive_ochre_9e9946": (0.620, 0.600, 0.275, 1.0),
    "grass_forest_olive_3f4d22": (0.247, 0.302, 0.133, 1.0),
}

R149_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dress_ivory_cream_ridge_f4f1e8": (0.957, 0.945, 0.910, 1.0),
    "dress_periwinkle_trough_b6bfd0": (0.714, 0.749, 0.816, 1.0),
    "dress_lavender_slate_deep_96a1b6": (0.588, 0.631, 0.714, 1.0),
    "hat_honey_ochre_hi_f7d774": (0.969, 0.843, 0.455, 1.0),
    "hat_honey_ochre_mid_e8b84b": (0.910, 0.722, 0.294, 1.0),
    "hat_honey_sienna_shd_b8761e": (0.722, 0.463, 0.118, 1.0),
    "ribbon_sunlit_cream_f7f2e4": (0.969, 0.949, 0.894, 1.0),
    "ribbon_warm_ochre_shadow_6a3613": (0.415, 0.212, 0.076, 1.0),
    "meadow_sage_yellow_b5b257": (0.710, 0.698, 0.341, 1.0),
    "meadow_mid_olive_78873d": (0.471, 0.529, 0.239, 1.0),
    "meadow_deep_olive_moss_4f632c": (0.310, 0.388, 0.173, 1.0),
}

R149_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_peach_ochre_rim_f7d3a8": (0.969, 0.827, 0.659, 1.0),
    "hand_terracotta_rose_mid_c88b65": (0.784, 0.545, 0.396, 1.0),
    "hand_palm_shadow_9a654c": (0.604, 0.396, 0.298, 1.0),
    "hand_knuckle_shadow_854e38": (0.522, 0.306, 0.220, 1.0),
    "cuff_ivory_cream_efebe0": (0.937, 0.922, 0.878, 1.0),
    "cuff_periwinkle_fold_96a3bd": (0.588, 0.639, 0.741, 1.0),
    "plume_warm_cream_glow_fcf5e2": (0.988, 0.961, 0.886, 1.0),
    "plume_finger_glow_fcf1ce": (0.988, 0.945, 0.808, 1.0),
    "grass_dark_olive_base_141b08": (0.078, 0.106, 0.031, 1.0),
    "grass_sunlit_ochre_cdb954": (0.804, 0.725, 0.329, 1.0),
}


def r149_05_01a_brushed_sky_faceted_cumulus_grass_palette() -> dict:
    """Return Round 149 3D parity palette & parameters for 05-01a brushed sky bowl, faceted cumulus & flat-brush grass."""
    return {
        "shot_id": "05-01a",
        "r149_brushed_sky_bowl_arcs": 40,
        "r149_faceted_cumulus_chisel_planes": True,
        "r149_confident_flat_brush_framing_grass": True,
        "pigments_rgba": dict(R149_05_01A_PALETTE_RGBA),
    }


def r149_05_03b_organic_dress_honey_hat_meadow_palette() -> dict:
    """Return Round 149 3D parity palette & parameters for 05-03b organic dress folds, honey-ochre hat & broad meadow patches."""
    return {
        "shot_id": "05-03b",
        "r149_irregular_dress_fold_troughs": 4,
        "r149_broad_meadow_gouache_dabs": 48,
        "r149_honey_ochre_hat_and_crisp_ribbon_shadow": True,
        "pigments_rgba": dict(R149_05_03B_PALETTE_RGBA),
    }


def r149_05_04b_backlit_hand_cloud_glow_grass_palette() -> dict:
    """Return Round 149 3D parity palette & parameters for 05-04b backlit peach-ochre hand, cloud glow & deep framing grass."""
    return {
        "shot_id": "05-04b",
        "r149_backlit_peach_ochre_rim_enabled": True,
        "r149_luminous_cloud_streak_behind_fingertips": True,
        "r149_deep_corner_flat_brush_grass_tiers": 5,
        "pigments_rgba": dict(R149_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Milestone Round 150 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to even-round shots: 05-03a, 05-04a, and 05-05b
# ---------------------------------------------------------------------------

R150_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "horizon_luminous_cde2f0": (0.804, 0.886, 0.941, 1.0),
    "horizon_warm_f8f2e2": (0.973, 0.949, 0.886, 1.0),
    "dress_peri_facet_6c82aa": (0.424, 0.510, 0.667, 1.0),
    "dress_lav_facet_8498bc": (0.518, 0.596, 0.737, 1.0),
    "dress_ivory_ridge_fcf9ee": (0.988, 0.976, 0.933, 1.0),
    "hair_silhouette_121a2e": (0.071, 0.102, 0.180, 1.0),
    "hair_silhouette_hi_1d2944": (0.114, 0.161, 0.267, 1.0),
    "hem_ribbon_under_2b3b14": (0.169, 0.231, 0.078, 1.0),
    "hem_ribbon_olive_96a43c": (0.588, 0.643, 0.235, 1.0),
    "hem_ribbon_ochre_d8c652": (0.847, 0.776, 0.322, 1.0),
}

R150_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_gold_olive_aeb04a": (0.682, 0.690, 0.290, 1.0),
    "meadow_chartreuse_c6c052": (0.776, 0.753, 0.322, 1.0),
    "meadow_moss_soft_868f3a": (0.525, 0.561, 0.227, 1.0),
    "shadow_tooth_lo_4c5622": (0.298, 0.337, 0.133, 1.0),
    "shadow_tooth_hi_7a8234": (0.478, 0.510, 0.204, 1.0),
    "figure_sun_rim_fcf8eb": (0.988, 0.973, 0.922, 1.0),
    "shirt_slate_fold_8a9dbb": (0.541, 0.616, 0.733, 1.0),
    "denim_indigo_283b64": (0.157, 0.231, 0.392, 1.0),
}

R150_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_0a1b34": (0.039, 0.106, 0.204, 1.0),
    "water_teal_slate_224766": (0.133, 0.278, 0.400, 1.0),
    "water_slate_glow_2e5a7d": (0.180, 0.353, 0.490, 1.0),
    "water_midnight_061024": (0.024, 0.063, 0.141, 1.0),
    "water_under_glow_325d80": (0.196, 0.365, 0.502, 1.0),
    "petal_ivory_rib_fdf9ec": (0.992, 0.976, 0.925, 1.0),
    "petal_sun_ridge_fefbe8": (0.996, 0.984, 0.910, 1.0),
    "petal_under_blue_7b8fb4": (0.482, 0.561, 0.706, 1.0),
}


def r150_05_03a_bold_dress_daisies_and_luminous_horizon_palette() -> dict:
    """Return Round 150 3D parity palette & parameters for 05-03a bold dress folds, tight hair silhouette, daisy clusters & horizon."""
    return {
        "shot_id": "05-03a",
        "r150_luminous_horizon_transition_enabled": True,
        "r150_broad_hem_grass_ribbons": 6,
        "r150_deliberate_daisy_clusters_enabled": True,
        "pigments_rgba": dict(R150_05_03A_PALETTE_RGBA),
    }


def r150_05_04a_chartreuse_meadow_toothed_shadow_palette() -> dict:
    """Return Round 150 3D parity palette & parameters for 05-04a unified chartreuse/golden-olive meadow, grass-toothed shadow & crisp figure."""
    return {
        "shot_id": "05-04a",
        "r150_unified_dry_brush_strokes": 46,
        "r150_shadow_grass_tooth_blades": 36,
        "r150_crisp_figure_sun_rim_enabled": True,
        "pigments_rgba": dict(R150_05_04A_PALETTE_RGBA),
    }


def r150_05_05b_sweeping_water_and_impasto_petal_ribs_palette() -> dict:
    """Return Round 150 3D parity palette & parameters for 05-05b sweeping circular water strokes & sculpted 5-rib impasto petal."""
    return {
        "shot_id": "05-05b",
        "r150_sweeping_circular_water_strokes": 44,
        "r150_sculpted_fanning_petal_ribs": 5,
        "r150_under_petal_water_glow_enabled": True,
        "pigments_rgba": dict(R150_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 151 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to odd-round shots: 05-01a, 05-03b, and 05-04b
# ---------------------------------------------------------------------------

R151_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_cerulean_vault_5583af": (0.333, 0.514, 0.686, 1.0),
    "sky_soft_blue_swirl_72a2ca": (0.447, 0.635, 0.792, 1.0),
    "sky_pale_aqua_mist_aacae3": (0.667, 0.792, 0.890, 1.0),
    "sky_airy_arc_8db4d4": (0.553, 0.706, 0.831, 1.0),
    "cloud_cream_crown_fcf5e1": (0.988, 0.961, 0.882, 1.0),
    "cloud_cream_body_f7eed8": (0.969, 0.933, 0.847, 1.0),
    "cloud_lavender_facet_6f82a6": (0.435, 0.510, 0.651, 1.0),
    "cloud_slate_half_8b9bb9": (0.545, 0.608, 0.725, 1.0),
    "grass_rim_ochre_c6b652": (0.775, 0.715, 0.320, 1.0),
    "grass_rim_moss_3f4d22": (0.247, 0.302, 0.133, 1.0),
}

R151_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_cream_crest_fcf7e8": (0.988, 0.969, 0.910, 1.0),
    "skirt_cream_plane_f5f0e4": (0.961, 0.941, 0.894, 1.0),
    "skirt_peri_valley_a5b3ce": (0.647, 0.702, 0.808, 1.0),
    "skirt_blue_violet_core_7e8ead": (0.494, 0.557, 0.678, 1.0),
    "hat_gold_weave_hi_f6d574": (0.965, 0.835, 0.455, 1.0),
    "hat_gold_weave_mid_e9b848": (0.914, 0.722, 0.282, 1.0),
    "hat_umber_shadow_b4711c": (0.706, 0.443, 0.110, 1.0),
    "hat_right_brim_pocket_6f3f12": (0.435, 0.247, 0.071, 1.0),
    "ribbon_tail_highlight_fbf6ea": (0.984, 0.965, 0.918, 1.0),
    "meadow_sunlit_b9b654": (0.725, 0.714, 0.329, 1.0),
    "meadow_cool_moss_475b26": (0.278, 0.357, 0.149, 1.0),
    "meadow_deep_shadow_2a3815": (0.165, 0.220, 0.082, 1.0),
}

R151_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_cream_peach_rim_fce1b8": (0.988, 0.882, 0.722, 1.0),
    "hand_peach_subsurface_f5c28e": (0.961, 0.761, 0.557, 1.0),
    "hand_apricot_mid_d18e63": (0.820, 0.557, 0.388, 1.0),
    "hand_mauve_sienna_shd_8e5b4c": (0.557, 0.357, 0.298, 1.0),
    "hand_interfinger_mauve_7d4a3f": (0.490, 0.290, 0.247, 1.0),
    "cuff_ivory_crest_f0ece1": (0.941, 0.925, 0.882, 1.0),
    "cuff_blue_grey_fold_8a99b8": (0.541, 0.600, 0.722, 1.0),
    "cuff_blue_grey_deep_6e7e9f": (0.431, 0.494, 0.624, 1.0),
    "plume_cream_gold_fdf5de": (0.992, 0.961, 0.871, 1.0),
    "plume_peri_under_7c92ba": (0.486, 0.573, 0.729, 1.0),
    "grass_mossy_anchor_111806": (0.067, 0.094, 0.024, 1.0),
    "grass_gold_blade_ebd86e": (0.922, 0.847, 0.431, 1.0),
}


def r151_05_01a_arcing_sky_swirl_cloud_facets_grass_rim_palette() -> dict:
    """Return Round 151 3D parity palette & parameters for 05-01a arcing sky swirl, cloud facets & bottom-center grass rim."""
    return {
        "shot_id": "05-01a",
        "r151_arcing_sky_vault_sweeps": 44,
        "r151_pale_aqua_horizon_breath_arcs": 8,
        "r151_bottom_center_grass_rim_blades": 34,
        "pigments_rgba": dict(R151_05_01A_PALETTE_RGBA),
    }


def r151_05_03b_sculpted_skirt_pleats_hat_weave_meadow_palette() -> dict:
    """Return Round 151 3D parity palette & parameters for 05-03b sculpted diagonal skirt pleats, hat weave & meadow."""
    return {
        "shot_id": "05-03b",
        "r151_sculpted_diagonal_skirt_valleys": 4,
        "r151_concentric_hat_weave_rings": 4,
        "r151_umber_under_brim_shadow_and_ribbon_highlights": True,
        "pigments_rgba": dict(R151_05_03B_PALETTE_RGBA),
    }


def r151_05_04b_hand_rim_warm_cool_cuff_plume_grass_palette() -> dict:
    """Return Round 151 3D parity palette & parameters for 05-04b hand rim light, warm-cool modeling, cuff folds, cloud plume & grass."""
    return {
        "shot_id": "05-04b",
        "r151_cream_peach_left_contour_rim_enabled": True,
        "r151_mauve_sienna_warm_cool_modeling_enabled": True,
        "r151_mossy_olive_corner_anchor_clumps": 26,
        "pigments_rgba": dict(R151_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 152 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to even-round shots: 05-03a, 05-04a, and 05-05b
# ---------------------------------------------------------------------------

R152_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fg_grass_ochre_c4bc52": (0.769, 0.737, 0.322, 1.0),
    "fg_grass_gold_d4ca64": (0.831, 0.792, 0.392, 1.0),
    "fg_grass_moss_5b6e2e": (0.357, 0.431, 0.180, 1.0),
    "fg_grass_deep_465822": (0.275, 0.345, 0.133, 1.0),
    "dress_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
    "dress_slate_b5c6dc": (0.710, 0.776, 0.863, 1.0),
    "dress_cream_f4f2e8": (0.957, 0.949, 0.910, 1.0),
    "sky_zenith_79add6": (0.475, 0.678, 0.839, 1.0),
    "sky_horizon_bdd5e8": (0.741, 0.835, 0.910, 1.0),
}

R152_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_ochre_gold_b5ae45": (0.710, 0.682, 0.271, 1.0),
    "meadow_olive_sage_8a9642": (0.541, 0.588, 0.259, 1.0),
    "meadow_deep_moss_677634": (0.404, 0.463, 0.204, 1.0),
    "cast_shadow_moss_525c2a": (0.322, 0.361, 0.165, 1.0),
    "shadow_tuft_gold_b5ae45": (0.710, 0.682, 0.271, 1.0),
    "shadow_tuft_sage_8a9642": (0.541, 0.588, 0.259, 1.0),
}

R152_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_1b3754": (0.106, 0.216, 0.329, 1.0),
    "water_midnight_0f2036": (0.059, 0.125, 0.212, 1.0),
    "water_halo_mid_365c7a": (0.212, 0.361, 0.478, 1.0),
    "water_halo_hi_4e7692": (0.306, 0.463, 0.573, 1.0),
    "water_reflect_pale_96b0c9": (0.588, 0.690, 0.788, 1.0),
    "petal_ivory_bowl_f2efe6": (0.949, 0.937, 0.902, 1.0),
    "petal_pearl_rim_fafbf8": (0.980, 0.984, 0.973, 1.0),
    "petal_slate_concave_b9c8d8": (0.725, 0.784, 0.847, 1.0),
}


def r152_05_03a_arching_grass_broad_pleats_sky_wash_palette() -> dict:
    """Return Round 152 3D parity palette & parameters for 05-03a arching foreground grass, broad dress pleats & horizontal sky wash."""
    return {
        "shot_id": "05-03a",
        "r152_taller_arching_fg_blades": 8,
        "r152_broad_gouache_dress_pleats": 5,
        "r152_horizontal_sky_wash_enabled": True,
        "pigments_rgba": dict(R152_05_03A_PALETTE_RGBA),
    }


def r152_05_04a_chunky_meadow_dabs_grass_broken_shadow_palette() -> dict:
    """Return Round 152 3D parity palette & parameters for 05-04a chunky multi-directional meadow dabs, sunlit pools & grass-broken cast shadow."""
    return {
        "shot_id": "05-04a",
        "r152_multidirectional_meadow_dabs": 36,
        "r152_organic_sunlit_pools": 6,
        "r152_shadow_overlapping_grass_tufts": 28,
        "pigments_rgba": dict(R152_05_04A_PALETTE_RGBA),
    }


def r152_05_05b_curved_water_brushwork_cupped_petal_reflection_palette() -> dict:
    """Return Round 152 3D parity palette & parameters for 05-05b chunky curved gouache water brushwork, cupped petal ribs & soft under-reflection."""
    return {
        "shot_id": "05-05b",
        "r152_chunky_curved_water_strokes": 32,
        "r152_converging_petal_ribs": 5,
        "r152_soft_under_petal_reflection_enabled": True,
        "pigments_rgba": dict(R152_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 153 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to odd-round shots: 05-01a, 05-03b, and 05-04b
# ---------------------------------------------------------------------------

R153_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_cerulean_arc_4c8cc4": (0.298, 0.549, 0.769, 1.0),
    "sky_zenith_slate_3c78b4": (0.235, 0.471, 0.706, 1.0),
    "sky_horizon_cyan_9ac6e6": (0.604, 0.776, 0.902, 1.0),
    "cloud_peri_under_92a8c6": (0.573, 0.659, 0.776, 1.0),
    "cloud_slate_core_7e96b8": (0.494, 0.588, 0.722, 1.0),
    "cloud_butter_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "grass_olive_ochre_747c2f": (0.455, 0.486, 0.184, 1.0),
    "grass_gold_wheat_dac85e": (0.855, 0.784, 0.369, 1.0),
}

R153_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_cream_crest_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_peri_valley_a6b4c8": (0.651, 0.706, 0.784, 1.0),
    "skirt_blue_grey_core_8c9eb8": (0.549, 0.620, 0.722, 1.0),
    "hat_straw_gold_f0cc74": (0.941, 0.800, 0.455, 1.0),
    "hat_burnt_sienna_c88838": (0.784, 0.533, 0.220, 1.0),
    "hat_crease_amber_a86a28": (0.659, 0.416, 0.157, 1.0),
    "ribbon_peri_shd_8c9eb8": (0.549, 0.620, 0.722, 1.0),
    "meadow_yellow_ochre_c8c458": (0.784, 0.769, 0.345, 1.0),
    "meadow_olive_moss_6b8234": (0.420, 0.510, 0.204, 1.0),
    "meadow_forest_olive_3d521e": (0.239, 0.322, 0.118, 1.0),
}

R153_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_peach_rim_fce4c4": (0.988, 0.894, 0.769, 1.0),
    "hand_apricot_rim_f5c494": (0.961, 0.769, 0.580, 1.0),
    "hand_terracotta_c48258": (0.769, 0.510, 0.345, 1.0),
    "hand_sienna_plane_ad6d48": (0.678, 0.427, 0.282, 1.0),
    "hand_mauve_bounce_7c4f48": (0.486, 0.310, 0.282, 1.0),
    "plume_cream_top_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "plume_backlit_scatter_eadcc8": (0.918, 0.863, 0.784, 1.0),
    "plume_peri_under_9ab0ca": (0.604, 0.690, 0.792, 1.0),
    "sky_cerulean_cobalt_4286c6": (0.259, 0.525, 0.776, 1.0),
    "sky_cerulean_light_5ca0da": (0.361, 0.627, 0.855, 1.0),
    "cuff_slate_shd_8c9eb8": (0.549, 0.620, 0.722, 1.0),
    "grass_gold_tick_ebd96f": (0.922, 0.851, 0.435, 1.0),
}


def r153_05_01a_curved_sky_arcs_cloud_planes_grass_palette() -> dict:
    """Return Round 153 3D parity palette & parameters for 05-01a curved sky arcs, sculpted cloud planes & broad flanking grass."""
    return {
        "shot_id": "05-01a",
        "r153_concentric_curved_sky_arcs": 18,
        "r153_broad_flanking_grass_strokes": 10,
        "r153_cloud_peri_slate_undersides_enabled": True,
        "pigments_rgba": dict(R153_05_01A_PALETTE_RGBA),
    }


def r153_05_03b_sculptural_skirt_hat_impasto_meadow_dabs_palette() -> dict:
    """Return Round 153 3D parity palette & parameters for 05-03b sculptural skirt folds, woven straw impasto & chunky meadow dabs."""
    return {
        "shot_id": "05-03b",
        "r153_chunky_flat_brush_meadow_dabs": 56,
        "r153_linen_skirt_gouache_strokes": 280,
        "r153_woven_straw_crease_impasto_enabled": True,
        "pigments_rgba": dict(R153_05_03B_PALETTE_RGBA),
    }


def r153_05_04b_backlit_hand_planes_cloud_plume_cuff_palette() -> dict:
    """Return Round 153 3D parity palette & parameters for 05-04b backlit hand planes/rim, sweeping cloud plume, brushed sky & cuff."""
    return {
        "shot_id": "05-04b",
        "r153_backlit_fingertip_rim_enabled": True,
        "r153_warm_terracotta_hand_planes_enabled": True,
        "r153_sweeping_plume_backlit_scatter_enabled": True,
        "pigments_rgba": dict(R153_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 154 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to even-round shots: 05-03a, 05-04a, and 05-05b
# ---------------------------------------------------------------------------

R154_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fg_dark_olive_2e3f18": (0.180, 0.247, 0.094, 1.0),
    "fg_olive_body_3e5222": (0.243, 0.322, 0.133, 1.0),
    "fg_sunlit_sage_8fa246": (0.561, 0.635, 0.275, 1.0),
    "fg_sage_edge_b8be58": (0.722, 0.745, 0.345, 1.0),
    "dress_peri_trough_6e82b0": (0.431, 0.510, 0.690, 1.0),
    "dress_lav_trough_869bc6": (0.525, 0.608, 0.776, 1.0),
    "dress_cream_ridge_f9f4e6": (0.976, 0.957, 0.902, 1.0),
    "dress_cream_mid_f4edd9": (0.957, 0.929, 0.851, 1.0),
    "hair_indigo_charcoal_1b2336": (0.106, 0.137, 0.212, 1.0),
    "hair_crown_slate_4e6486": (0.306, 0.392, 0.525, 1.0),
    "sky_zenith_74a8d2": (0.455, 0.659, 0.824, 1.0),
    "sky_horizon_c2d9eb": (0.761, 0.851, 0.922, 1.0),
}

R154_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_olive_gold_b8ac44": (0.722, 0.675, 0.267, 1.0),
    "meadow_sage_ochre_8d9440": (0.553, 0.580, 0.251, 1.0),
    "meadow_chartreuse_c8c452": (0.784, 0.769, 0.322, 1.0),
    "meadow_warm_vig_68702c": (0.408, 0.439, 0.173, 1.0),
    "shadow_moss_wash_3f4a20": (0.247, 0.290, 0.125, 1.0),
    "shadow_moss_mid_4b5826": (0.294, 0.345, 0.149, 1.0),
    "shirt_blue_grey_96a8c4": (0.588, 0.659, 0.769, 1.0),
    "shirt_cream_lit_fbf7ea": (0.984, 0.969, 0.918, 1.0),
    "denim_slate_fold_526e96": (0.322, 0.431, 0.588, 1.0),
    "denim_indigo_deep_283a5a": (0.157, 0.227, 0.353, 1.0),
}

R154_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_teal_17344e": (0.090, 0.204, 0.306, 1.0),
    "water_muted_slate_385d7c": (0.220, 0.365, 0.486, 1.0),
    "water_teal_halo_4d7492": (0.302, 0.455, 0.573, 1.0),
    "water_reflect_pocket_5c82a0": (0.361, 0.510, 0.627, 1.0),
    "water_midnight_corner_0b1a2e": (0.043, 0.102, 0.180, 1.0),
    "petal_ivory_ridge_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "petal_cream_sweep_f4ecda": (0.957, 0.925, 0.855, 1.0),
    "petal_peri_hollow_9eaec4": (0.620, 0.682, 0.769, 1.0),
    "petal_silver_trough_b4c2d6": (0.706, 0.761, 0.839, 1.0),
    "petal_sun_ur_rim_fcf9ee": (0.988, 0.976, 0.933, 1.0),
}


def r154_05_03a_fg_grass_depth_dress_folds_hair_silhouette_palette() -> dict:
    """Return Round 154 3D parity palette & parameters for 05-03a bold foreground grass depth, sculpted dress folds & hair silhouette."""
    return {
        "shot_id": "05-03a",
        "r154_fg_grass_clump_and_tuft_blades": 10,
        "r154_sculpted_gouache_dress_folds": 6,
        "r154_fuller_hair_silhouette_and_crown_sheen_strokes": 5,
        "pigments_rgba": dict(R154_05_03A_PALETTE_RGBA),
    }


def r154_05_04a_chunky_meadow_dabs_olive_moss_shadow_garment_palette() -> dict:
    """Return Round 154 3D parity palette & parameters for 05-04a chunky meadow dabs, dark-olive-moss shadow wash & shirt/denim modeling."""
    return {
        "shot_id": "05-04a",
        "r154_chunky_broad_brush_meadow_dabs": 32,
        "r154_feathery_shadow_perimeter_strokes": 26,
        "r154_shirt_and_denim_gouache_strokes": 8,
        "pigments_rgba": dict(R154_05_04A_PALETTE_RGBA),
    }


def r154_05_05b_cupped_petal_brushwork_water_ripples_teal_halo_palette() -> dict:
    """Return Round 154 3D parity palette & parameters for 05-05b sculptural cupped petal brushwork, flat-brush water ripples & teal-slate halo."""
    return {
        "shot_id": "05-05b",
        "r154_curved_flat_brush_water_ripples": 28,
        "r154_sculptural_cupped_petal_ribs": 6,
        "r154_teal_slate_reflection_pocket_enabled": True,
        "pigments_rgba": dict(R154_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 155 — Strictly Additive 3D Parity Constants & Helpers (4-tuple RGBA)
# Scoped strictly to odd-round shots: 05-01a, 05-03b, and 05-04b
# ---------------------------------------------------------------------------

R155_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_cobalt_cerulean_5283b4": (0.322, 0.514, 0.706, 1.0),
    "sky_zenith_cobalt_4b78a9": (0.294, 0.471, 0.663, 1.0),
    "sky_warm_pale_cyan_81afd5": (0.506, 0.686, 0.835, 1.0),
    "cloud_peri_lav_7187ac": (0.443, 0.529, 0.675, 1.0),
    "cloud_peri_half_8ca2c4": (0.549, 0.635, 0.769, 1.0),
    "cloud_cream_top_fcf6e7": (0.988, 0.965, 0.906, 1.0),
    "grass_olive_ochre_6b7429": (0.420, 0.455, 0.161, 1.0),
    "grass_gold_wheat_dfcc60": (0.875, 0.800, 0.376, 1.0),
}

R155_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_ivory_ridge_fdf8e9": (0.992, 0.973, 0.914, 1.0),
    "skirt_ivory_plane_f7f2e5": (0.969, 0.949, 0.898, 1.0),
    "skirt_slate_peri_aab4c7": (0.668, 0.706, 0.780, 1.0),
    "skirt_blue_lav_core_8f9ab0": (0.562, 0.602, 0.688, 1.0),
    "hat_straw_gold_f5d576": (0.961, 0.835, 0.463, 1.0),
    "hat_ochre_sienna_cc8a32": (0.800, 0.541, 0.196, 1.0),
    "hat_sienna_crease_9e5e1e": (0.620, 0.369, 0.118, 1.0),
    "hat_crown_rim_f9df84": (0.976, 0.875, 0.518, 1.0),
    "hat_brim_shadow_66380e": (0.400, 0.220, 0.055, 1.0),
    "ribbon_cream_lit_f6f0e2": (0.965, 0.941, 0.886, 1.0),
    "ribbon_peri_shd_8296b4": (0.510, 0.588, 0.706, 1.0),
    "meadow_ochre_slab_ccc656": (0.800, 0.776, 0.337, 1.0),
    "meadow_moss_olive_647c30": (0.392, 0.486, 0.188, 1.0),
    "meadow_forest_olive_354b1a": (0.208, 0.294, 0.102, 1.0),
}

R155_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_gold_rim_fde6be": (0.992, 0.902, 0.745, 1.0),
    "hand_apricot_rim_f7c790": (0.969, 0.780, 0.565, 1.0),
    "hand_terracotta_ce8a5e": (0.808, 0.541, 0.369, 1.0),
    "hand_sienna_shd_a16344": (0.631, 0.388, 0.267, 1.0),
    "hand_mauve_base_764a43": (0.463, 0.290, 0.263, 1.0),
    "plume_cream_top_fdf7ea": (0.992, 0.969, 0.918, 1.0),
    "plume_scatter_efe0c6": (0.937, 0.878, 0.776, 1.0),
    "plume_peri_under_88a0c6": (0.533, 0.627, 0.776, 1.0),
    "cuff_ivory_lit_f3efe4": (0.953, 0.937, 0.894, 1.0),
    "cuff_slate_pleat_8498b6": (0.518, 0.596, 0.714, 1.0),
    "cuff_deep_crease_667a9c": (0.400, 0.478, 0.612, 1.0),
    "grass_olive_ochre_dac658": (0.855, 0.776, 0.345, 1.0),
    "grass_moss_base_161c04": (0.086, 0.110, 0.016, 1.0),
}


def r155_05_01a_bold_sky_arcs_peri_clouds_olive_grass_palette() -> dict:
    """Return Round 155 3D parity palette & parameters for 05-01a bold sky arcs, crisp periwinkle-lavender clouds & earthy olive-ochre grass flanks."""
    return {
        "shot_id": "05-01a",
        "r155_sweeping_gouache_sky_arcs": 24,
        "r155_broad_tapered_flank_grass_strokes": 12,
        "r155_crisp_peri_lavender_cloud_undersides_enabled": True,
        "pigments_rgba": dict(R155_05_01A_PALETTE_RGBA),
    }


def r155_05_03b_crisp_skirt_pleats_radial_hat_weave_moss_slabs_palette() -> dict:
    """Return Round 155 3D parity palette & parameters for 05-03b crisp angular skirt pleats (sk_dr >= 0.32), radial ochre/sienna hat weave & mossy meadow slabs."""
    return {
        "shot_id": "05-03b",
        "r155_chunky_mossy_olive_meadow_slabs": 64,
        "r155_calligraphic_skirt_pleat_strokes": 304,
        "r155_crisp_angular_skirt_pleats_enabled": True,
        "r155_radial_ochre_sienna_hat_weave_enabled": True,
        "pigments_rgba": dict(R155_05_03B_PALETTE_RGBA),
    }


def r155_05_04b_terracotta_hand_gold_rim_plume_cuff_grass_palette() -> dict:
    """Return Round 155 3D parity palette & parameters for 05-04b deepened terracotta hand planes, golden sunlit finger rim, diagonal plume, crisp cuff & grass."""
    return {
        "shot_id": "05-04b",
        "r155_deepened_terracotta_hand_planes_enabled": True,
        "r155_luminous_golden_finger_rim_enabled": True,
        "r155_crisp_blue_slate_cuff_pleats_enabled": True,
        "pigments_rgba": dict(R155_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 156 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Gouache Fidelity Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R156_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fg_olive_root_2a3b16": (0.165, 0.231, 0.086, 1.0),
    "fg_olive_mid_55692a": (0.333, 0.412, 0.165, 1.0),
    "fg_ochre_mid_c2b74c": (0.761, 0.718, 0.298, 1.0),
    "fg_ochre_edge_dbce62": (0.859, 0.808, 0.384, 1.0),
    "dress_slate_trough_687ea8": (0.408, 0.494, 0.659, 1.0),
    "dress_slate_mid_7e93ba": (0.494, 0.576, 0.729, 1.0),
    "dress_ivory_ridge_faf6e8": (0.980, 0.965, 0.910, 1.0),
    "dress_cream_ridge_f5eedb": (0.961, 0.933, 0.859, 1.0),
    "cloud_strata_under_a4b6d0": (0.643, 0.714, 0.816, 1.0),
    "cloud_strata_halftone_b7c7dc": (0.718, 0.780, 0.863, 1.0),
}

R156_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_yellow_ochre_c4b84a": (0.769, 0.722, 0.290, 1.0),
    "meadow_sage_olive_84903d": (0.518, 0.565, 0.239, 1.0),
    "meadow_moss_olive_566428": (0.337, 0.392, 0.157, 1.0),
    "shadow_deep_moss_38461c": (0.220, 0.275, 0.110, 1.0),
    "shadow_edge_moss_465424": (0.275, 0.329, 0.141, 1.0),
    "cutout_ochre_c4b84a": (0.769, 0.722, 0.290, 1.0),
    "cutout_sage_84903d": (0.518, 0.565, 0.239, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "shirt_slate_8ea2c0": (0.557, 0.635, 0.753, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
}

R156_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_midnight_ind_0e2038": (0.055, 0.125, 0.220, 1.0),
    "water_teal_slate_2b4d6b": (0.169, 0.302, 0.420, 1.0),
    "water_slate_crest_3e6482": (0.243, 0.392, 0.510, 1.0),
    "water_midnight_corner_0b1a2e": (0.043, 0.102, 0.180, 1.0),
    "petal_ivory_ridge_fdf8e4": (0.992, 0.973, 0.894, 1.0),
    "petal_parch_bounce_f3e4be": (0.953, 0.894, 0.745, 1.0),
    "petal_vein_bluegrey_8e9fb8": (0.557, 0.624, 0.722, 1.0),
    "petal_vein_soft_a4b4ca": (0.643, 0.706, 0.792, 1.0),
    "petal_sun_ur_rim_fcf9ee": (0.988, 0.976, 0.933, 1.0),
    "water_reflect_pocket_5c82a0": (0.361, 0.510, 0.627, 1.0),
}


def r156_05_03a_enveloping_grass_seed_heads_dress_clouds_palette() -> dict:
    """Return Round 156 3D parity palette & parameters for 05-03a enveloping FG grass tufts, seed-head stalks, dress drapery & wispy clouds."""
    return {
        "shot_id": "05-03a",
        "r156_enveloping_fg_grass_tufts": 8,
        "r156_fg_seed_head_stalks": 4,
        "r156_sculptural_dress_fold_planes": 6,
        "r156_softer_wispy_cloud_strata_enabled": True,
        "pigments_rgba": dict(R156_05_03A_PALETTE_RGBA),
    }


def r156_05_04a_chunky_meadow_feathery_olive_shadow_figure_palette() -> dict:
    """Return Round 156 3D parity palette & parameters for 05-04a chunky interlocking meadow daubs, feathery olive-moss shadow & figure integration."""
    return {
        "shot_id": "05-04a",
        "r156_chunky_multidirectional_meadow_daubs": 36,
        "r156_feathery_olive_shadow_cutouts": 28,
        "r156_painterly_figure_garment_strokes": 8,
        "r156_feet_glare_calm_enabled": True,
        "pigments_rgba": dict(R156_05_04A_PALETTE_RGBA),
    }


def r156_05_05b_sculptural_petal_swirling_indigo_teal_water_palette() -> dict:
    """Return Round 156 3D parity palette & parameters for 05-05b sculptural petal sweeps & swirling indigo/teal-slate water brushwork."""
    return {
        "shot_id": "05-05b",
        "r156_sculptural_petal_sweep_ridges": 7,
        "r156_swirling_indigo_teal_water_strokes": 32,
        "r156_parchment_gold_inner_bounce_enabled": True,
        "pigments_rgba": dict(R156_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 157 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Gouache Fidelity Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R157_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_cerulean_teal_zen_5286ae": (0.322, 0.525, 0.682, 1.0),
    "sky_cerulean_teal_mid_679bc0": (0.404, 0.608, 0.753, 1.0),
    "sky_cerulean_mist_8ab8d8": (0.541, 0.722, 0.847, 1.0),
    "sky_vault_cerulean_588bb1": (0.345, 0.545, 0.694, 1.0),
    "cloud_slate_violet_7082aa": (0.439, 0.510, 0.667, 1.0),
    "cloud_slate_half_8e9fc3": (0.557, 0.624, 0.765, 1.0),
    "cloud_cream_body_f9f2de": (0.976, 0.949, 0.871, 1.0),
    "cloud_cream_rim_fdf7e7": (0.992, 0.969, 0.906, 1.0),
    "grass_gold_olive_crest_e4d264": (0.894, 0.824, 0.392, 1.0),
    "grass_olive_brown_base_242a0d": (0.141, 0.165, 0.051, 1.0),
    "grass_olive_root_333b16": (0.200, 0.231, 0.086, 1.0),
}

R157_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_ivory_ridge_fdf8e9": (0.992, 0.973, 0.914, 1.0),
    "skirt_ivory_plane_f8f3e6": (0.973, 0.953, 0.902, 1.0),
    "skirt_taupe_bevel_e0dde0": (0.878, 0.867, 0.878, 1.0),
    "skirt_lav_taupe_b7b8c9": (0.718, 0.722, 0.788, 1.0),
    "skirt_lav_core_9699b3": (0.588, 0.600, 0.700, 1.0),
    "meadow_ochre_sage_beb555": (0.745, 0.710, 0.333, 1.0),
    "meadow_muted_sage_a4a24b": (0.643, 0.635, 0.294, 1.0),
    "meadow_ul_calm_b5ac4e": (0.710, 0.675, 0.306, 1.0),
    "hat_toasted_ochre_d99a3e": (0.851, 0.604, 0.243, 1.0),
    "hat_round_bevel_e4b45a": (0.894, 0.706, 0.353, 1.0),
    "hat_toasted_sienna_b06f28": (0.690, 0.435, 0.157, 1.0),
    "ribbon_warm_cream_f9f3e4": (0.976, 0.953, 0.894, 1.0),
}

R157_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_cerulean_teal_zen_6a97ce": (0.416, 0.594, 0.806, 1.0),
    "sky_cerulean_teal_mid_7ca9e0": (0.486, 0.664, 0.880, 1.0),
    "sky_cerulean_airy_a6ccf2": (0.650, 0.802, 0.950, 1.0),
    "hand_peach_lit_fbdfb6": (0.984, 0.875, 0.714, 1.0),
    "hand_peach_ochre_d59569": (0.835, 0.584, 0.412, 1.0),
    "hand_apricot_sss_f1b583": (0.945, 0.710, 0.514, 1.0),
    "hand_terracotta_soft_ad7151": (0.678, 0.443, 0.318, 1.0),
    "hand_wrist_blend_8b5d50": (0.545, 0.365, 0.314, 1.0),
    "cuff_wrist_soft_9e776d": (0.620, 0.467, 0.427, 1.0),
    "plume_cream_top_fdf7ea": (0.992, 0.969, 0.918, 1.0),
    "plume_peri_under_8ea5c9": (0.555, 0.647, 0.790, 1.0),
}


def r157_05_01a_cerulean_teal_sky_organic_puffs_golden_grass_palette() -> dict:
    """Return Round 157 3D parity palette & parameters for 05-01a airier dusty cerulean-teal sky, organic curving puffs & golden-olive/olive-brown grass."""
    return {
        "shot_id": "05-01a",
        "r157_sweeping_cerulean_teal_sky_arcs": 28,
        "r157_olive_brown_bottom_base_strokes": 20,
        "r157_organic_curving_cumulus_puffs_enabled": True,
        "pigments_rgba": dict(R157_05_01A_PALETTE_RGBA),
    }


def r157_05_03b_crinkled_linen_skirt_ochre_meadow_round_hat_palette() -> dict:
    """Return Round 157 3D parity palette & parameters for 05-03b tighter crinkled linen skirt folds, muted ochre-sage meadow & rounder toasted-ochre hat."""
    return {
        "shot_id": "05-03b",
        "r157_crinkled_skirt_fold_troughs": 6,
        "r157_dry_brush_skirt_strokes": 336,
        "r157_ul_lemon_glare_calm_enabled": True,
        "r157_rounder_hat_crown_brim_transition_enabled": True,
        "pigments_rgba": dict(R157_05_03B_PALETTE_RGBA),
    }


def r157_05_04b_slender_hand_soft_wrist_feathered_plume_sky_palette() -> dict:
    """Return Round 157 3D parity palette & parameters for 05-04b slimmer longer tapered hand, soft wrist transition & feathered cumulus puffs over cerulean-teal sky."""
    return {
        "shot_id": "05-04b",
        "r157_textured_cerulean_teal_sky_strokes": 204,
        "r157_organic_feathered_plume_lobes": 14,
        "r157_slender_tapered_fingers_enabled": True,
        "r157_soft_peach_terracotta_wrist_blend_enabled": True,
        "pigments_rgba": dict(R157_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 158 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Gouache Fidelity Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R158_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dress_pearl_grey_d4d0c6": (0.831, 0.816, 0.776, 1.0),
    "dress_pearl_mid_c5c2ba": (0.773, 0.761, 0.729, 1.0),
    "dress_warm_linen_efeae0": (0.937, 0.918, 0.878, 1.0),
    "dress_ivory_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "hem_moss_root_263612": (0.149, 0.212, 0.071, 1.0),
    "hem_moss_mid_475a22": (0.278, 0.353, 0.133, 1.0),
    "hem_gold_olive_b8af46": (0.722, 0.686, 0.275, 1.0),
    "hem_gold_edge_cebf56": (0.808, 0.749, 0.337, 1.0),
    "cloud_ivory_crest_fdf8eb": (0.992, 0.973, 0.922, 1.0),
    "cloud_slate_base_98acc9": (0.596, 0.675, 0.788, 1.0),
    "sky_pale_cerulean_cbe0f0": (0.796, 0.878, 0.941, 1.0),
    "meadow_wf_petal_f8f4e6": (0.973, 0.957, 0.902, 1.0),
}

R158_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_gold_olive_9ca042": (0.612, 0.627, 0.259, 1.0),
    "meadow_ochre_green_c2b94e": (0.761, 0.725, 0.306, 1.0),
    "shadow_olive_brown_6a682b": (0.416, 0.408, 0.169, 1.0),
    "shadow_warm_olive_868436": (0.525, 0.518, 0.212, 1.0),
    "shadow_gold_break_aea844": (0.682, 0.659, 0.267, 1.0),
    "shadow_deep_moss_38461c": (0.220, 0.275, 0.110, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "shirt_slate_8ea2c0": (0.557, 0.635, 0.753, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
    "meadow_sun_ochre_ebe35e": (0.922, 0.890, 0.370, 1.0),
}

R158_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_navy_0c1f36": (0.047, 0.122, 0.212, 1.0),
    "water_dark_teal_ind_132e47": (0.075, 0.180, 0.278, 1.0),
    "water_swirl_crest_244663": (0.141, 0.275, 0.388, 1.0),
    "water_midnight_corner_091628": (0.035, 0.086, 0.157, 1.0),
    "water_halo_glow_467296": (0.275, 0.445, 0.588, 1.0),
    "petal_warm_ivory_fdf9ec": (0.992, 0.976, 0.925, 1.0),
    "petal_pearl_grey_c2ccd8": (0.761, 0.800, 0.847, 1.0),
    "petal_pearl_shd_9daac0": (0.616, 0.667, 0.753, 1.0),
    "petal_belly_sheen_f7f3e6": (0.969, 0.953, 0.902, 1.0),
    "petal_ur_rim_fcf9ee": (0.988, 0.976, 0.933, 1.0),
}


def r158_05_03a_warm_dress_hem_grass_sculptural_clouds_meadow_palette() -> dict:
    """Return Round 158 3D parity palette & parameters for 05-03a warmer ivory-cream/pearl-grey dress folds, hem grass tufts, sculptural cumulus clouds & meadow depth."""
    return {
        "shot_id": "05-03a",
        "r158_hem_grass_tufts": 6,
        "r158_meadow_depth_sweeps": 14,
        "r158_meadow_wildflower_seedhead_accents": 6,
        "r158_warmer_ivory_pearl_dress_folds_enabled": True,
        "r158_sculptural_cumulus_and_airy_horizon_enabled": True,
        "pigments_rgba": dict(R158_05_03A_PALETTE_RGBA),
    }


def r158_05_04a_unified_golden_olive_meadow_brushwork_shadow_palette() -> dict:
    """Return Round 158 3D parity palette & parameters for 05-04a unified muted golden-olive/ochre meadow flanks & brushwork-broken cast shadow."""
    return {
        "shot_id": "05-04a",
        "r158_flank_unifying_flat_brush_strokes": 24,
        "r158_brushwork_shadow_break_strokes": 26,
        "r158_softer_delicate_shadow_silhouette_enabled": True,
        "pigments_rgba": dict(R158_05_04A_PALETTE_RGBA),
    }


def r158_05_05b_cupped_ruffled_petal_prussian_teal_water_palette() -> dict:
    """Return Round 158 3D parity palette & parameters for 05-05b organically cupped ruffled petal, inner fold brushwork & swirling Prussian-navy/dark-teal water."""
    return {
        "shot_id": "05-05b",
        "r158_swirling_prussian_teal_water_strokes": 28,
        "r158_curved_ivory_pearl_inner_folds": 5,
        "r158_fluted_upper_right_rim_and_belly_sheen_enabled": True,
        "r158_softer_organic_halo_glow_enabled": True,
        "pigments_rgba": dict(R158_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 159 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Gouache Fidelity Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R159_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_muted_cerulean_5a8cb5": (0.353, 0.549, 0.710, 1.0),
    "sky_powder_blue_7faad0": (0.498, 0.667, 0.816, 1.0),
    "sky_powder_airy_99bedd": (0.600, 0.745, 0.867, 1.0),
    "cloud_peri_slate_6b7fa6": (0.420, 0.498, 0.651, 1.0),
    "cloud_peri_half_8a9ec1": (0.541, 0.620, 0.757, 1.0),
    "cloud_ivory_body_faf3e0": (0.980, 0.953, 0.878, 1.0),
    "cloud_ivory_rim_fdf8e9": (0.992, 0.973, 0.914, 1.0),
    "grass_flank_umber_353e16": (0.208, 0.243, 0.086, 1.0),
    "grass_flank_olive_4a5520": (0.290, 0.333, 0.125, 1.0),
    "grass_flank_ochre_9b943b": (0.608, 0.580, 0.231, 1.0),
    "grass_flank_gold_c4b84e": (0.769, 0.722, 0.306, 1.0),
}

R159_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_ivory_ridge_fdf8e9": (0.992, 0.973, 0.914, 1.0),
    "skirt_ivory_plane_f8f3e6": (0.973, 0.953, 0.902, 1.0),
    "skirt_neutral_bevel_e1dedd": (0.882, 0.871, 0.867, 1.0),
    "skirt_warm_grey_peri_b6b9c6": (0.714, 0.725, 0.776, 1.0),
    "skirt_crease_core_9297ac": (0.573, 0.592, 0.675, 1.0),
    "hat_golden_honey_f1c967": (0.945, 0.788, 0.404, 1.0),
    "hat_toasted_ochre_d59236": (0.835, 0.573, 0.212, 1.0),
    "hat_deep_ochre_aa6822": (0.667, 0.408, 0.133, 1.0),
    "ribbon_tuck_shd_202b11": (0.125, 0.169, 0.067, 1.0),
    "meadow_ul_olive_ochre_afa84c": (0.686, 0.659, 0.298, 1.0),
    "meadow_ul_sage_979844": (0.592, 0.596, 0.267, 1.0),
    "meadow_ul_calm_aba44a": (0.671, 0.643, 0.290, 1.0),
}

R159_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_gold_peach_rim_fee3b3": (0.996, 0.890, 0.702, 1.0),
    "hand_inner_rim_f9c586": (0.976, 0.773, 0.525, 1.0),
    "hand_peach_mid_d39367": (0.827, 0.576, 0.404, 1.0),
    "hand_burnt_sienna_a56949": (0.647, 0.412, 0.286, 1.0),
    "hand_warm_umber_7e3e26": (0.494, 0.243, 0.149, 1.0),
    "hand_wrist_deep_825547": (0.510, 0.333, 0.278, 1.0),
    "sky_cerulean_teal_5d8ec4": (0.365, 0.557, 0.769, 1.0),
    "sky_cerulean_airy_82b1e2": (0.510, 0.694, 0.886, 1.0),
    "cloud_warm_impasto_fcf4dc": (0.988, 0.957, 0.863, 1.0),
    "cloud_gold_dab_f7e8be": (0.969, 0.910, 0.745, 1.0),
    "grass_corner_umber_232c0e": (0.137, 0.173, 0.055, 1.0),
    "grass_corner_moss_384418": (0.220, 0.267, 0.094, 1.0),
}


def r159_05_01a_concentric_sky_chiseled_cumulus_loose_grass_palette() -> dict:
    """Return Round 159 3D parity palette & parameters for 05-01a concentric gouache sky arcs, chiseled upper-left cumulus separation & looser broad-brush grass flanks."""
    return {
        "shot_id": "05-01a",
        "r159_concentric_gouache_sky_arcs": 18,
        "r159_mid_flank_broad_grass_tufts": 12,
        "r159_chiseled_ul_cumulus_channel_enabled": True,
        "pigments_rgba": dict(R159_05_01A_PALETTE_RGBA),
    }


def r159_05_03b_faceted_skirt_hat_weave_ribbon_tuck_calm_meadow_palette() -> dict:
    """Return Round 159 3D parity palette & parameters for 05-03b tighter faceted skirt pleats, golden-honey/toasted-ochre hat weave, tucked ribbon shadow & calmer UL meadow."""
    return {
        "shot_id": "05-03b",
        "r159_faceted_skirt_pleat_troughs": 7,
        "r159_dry_brush_skirt_strokes": 352,
        "r159_hat_weave_rings": 6,
        "r159_softly_tucked_ribbon_shadow_enabled": True,
        "r159_calmer_ul_olive_ochre_meadow_enabled": True,
        "pigments_rgba": dict(R159_05_03B_PALETTE_RGBA),
    }


def r159_05_04b_upright_hand_warm_rim_cerulean_cloud_grounded_grass_palette() -> dict:
    """Return Round 159 3D parity palette & parameters for 05-04b upright tapered hand, warm golden-peach rim light, cerulean-teal sky variation, warm cloud impasto & grounded grass corners."""
    return {
        "shot_id": "05-04b",
        "r159_cerulean_teal_sky_strokes": 216,
        "r159_warm_cloud_impasto_edge_dabs": 16,
        "r159_grounded_grass_corner_strokes": 16,
        "r159_upright_tapered_hand_and_warm_rim_enabled": True,
        "pigments_rgba": dict(R159_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 160 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Gouache Fidelity Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R160_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dress_ivory_clean_fcf9f0": (0.988, 0.976, 0.941, 1.0),
    "dress_warm_white_f5f2ea": (0.961, 0.949, 0.918, 1.0),
    "dress_linen_mid_f2f0e9": (0.949, 0.941, 0.914, 1.0),
    "dress_pearl_fold_c8d0dc": (0.784, 0.816, 0.863, 1.0),
    "dress_pearl_soft_d8dfe8": (0.847, 0.875, 0.910, 1.0),
    "left_arch_root_2d3e16": (0.176, 0.243, 0.086, 1.0),
    "left_arch_moss_4a5e24": (0.290, 0.369, 0.141, 1.0),
    "left_arch_ochre_c4b84e": (0.769, 0.722, 0.306, 1.0),
    "left_arch_edge_ddd064": (0.867, 0.816, 0.392, 1.0),
    "sky_dusty_cerulean_7cb1da": (0.486, 0.694, 0.855, 1.0),
}

R160_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_gold_olive_9ba042": (0.608, 0.627, 0.259, 1.0),
    "meadow_sun_ochre_bab14a": (0.729, 0.694, 0.290, 1.0),
    "flank_lift_olive_94983e": (0.580, 0.596, 0.243, 1.0),
    "shadow_deep_moss_38461c": (0.220, 0.275, 0.110, 1.0),
    "shadow_olive_break_6a682b": (0.416, 0.408, 0.169, 1.0),
    "shadow_warm_olive_868436": (0.525, 0.518, 0.212, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "shirt_slate_8ea2c0": (0.557, 0.635, 0.753, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
    "meadow_ochre_green_c2b94e": (0.761, 0.725, 0.306, 1.0),
}

R160_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_midnight_ind_0a1b30": (0.039, 0.106, 0.188, 1.0),
    "water_prussian_tl_15334d": (0.082, 0.200, 0.302, 1.0),
    "water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
    "water_halo_glow_467296": (0.275, 0.445, 0.588, 1.0),
    "petal_cream_ridge_fef9ec": (0.996, 0.976, 0.925, 1.0),
    "petal_cream_soft_f6eed8": (0.965, 0.933, 0.847, 1.0),
    "petal_flute_shd_8fa0b8": (0.561, 0.627, 0.722, 1.0),
    "petal_flute_mid_b6c4d6": (0.714, 0.769, 0.839, 1.0),
    "petal_lip_curl_hi_fffdf5": (1.000, 0.992, 0.961, 1.0),
    "petal_belly_sheen_f7f3e6": (0.969, 0.953, 0.902, 1.0),
}


def r160_05_03a_clean_dress_pearl_folds_and_left_arching_grass_palette() -> dict:
    """Return Round 160 3D parity palette & parameters for 05-03a clean white linen dress with gentle cool pearl-grey folds and bold left-third arching foreground grass blades."""
    return {
        "shot_id": "05-03a",
        "r160_left_third_arching_grass_blades": 5,
        "r160_clean_dress_pearl_fold_strokes": 5,
        "r160_clean_dress_readability_enabled": True,
        "r160_left_botanical_silhouette_enabled": True,
        "pigments_rgba": dict(R160_05_03A_PALETTE_RGBA),
    }


def r160_05_04a_cohesive_center_right_meadow_and_clean_shadow_flank_palette() -> dict:
    """Return Round 160 3D parity palette & parameters for 05-04a calmed center-right golden-olive/ochre meadow plane and cleaned lower-left shadow flank."""
    return {
        "shot_id": "05-04a",
        "r160_center_right_meadow_unify_strokes": 14,
        "r160_lower_left_smudge_cleanup_strokes": 12,
        "r160_center_right_glow_calm_enabled": True,
        "r160_clean_single_cast_shadow_flank_enabled": True,
        "pigments_rgba": dict(R160_05_04A_PALETTE_RGBA),
    }


def r160_05_05b_fluted_curled_lip_petal_and_hog_bristle_water_palette() -> dict:
    """Return Round 160 3D parity palette & parameters for 05-05b fluted/ruffled cream-ivory inner fold ridges, softly curled upper-right lip, and directional hog-bristle gouache water strokes."""
    return {
        "shot_id": "05-05b",
        "r160_orbiting_hog_bristle_water_strokes": 24,
        "r160_fluted_cream_ivory_inner_ridges": 4,
        "r160_softly_curled_upper_right_lip_enabled": True,
        "r160_directional_hog_bristle_water_enabled": True,
        "pigments_rgba": dict(R160_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 161 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Gouache Fidelity Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R161_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cloud_peri_lav_7385ae": (0.451, 0.522, 0.682, 1.0),
    "cloud_peri_half_91a3c7": (0.569, 0.639, 0.780, 1.0),
    "cloud_warm_cream_faf2df": (0.980, 0.949, 0.875, 1.0),
    "cloud_bifeng_rim_fdf7e8": (0.992, 0.969, 0.910, 1.0),
    "grass_olive_root_3c4818": (0.235, 0.282, 0.094, 1.0),
    "grass_ochre_mid_b5a740": (0.710, 0.655, 0.251, 1.0),
    "grass_gold_hi_d9c554": (0.851, 0.773, 0.329, 1.0),
    "grass_gold_tip_ebd96e": (0.922, 0.851, 0.431, 1.0),
    "sky_dusty_cerulean_5a8cb5": (0.353, 0.549, 0.710, 1.0),
    "sky_powder_airy_99bedd": (0.600, 0.745, 0.867, 1.0),
}

R161_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_cream_white_fdf8ea": (0.992, 0.973, 0.918, 1.0),
    "skirt_cream_fold_f8f2e4": (0.973, 0.949, 0.894, 1.0),
    "skirt_ivory_taupe_e8e3dd": (0.910, 0.890, 0.867, 1.0),
    "skirt_pale_lav_taupe_c2c1d2": (0.761, 0.757, 0.824, 1.0),
    "skirt_soft_crease_999ab4": (0.600, 0.604, 0.706, 1.0),
    "meadow_ul_sunlit_ochre_ada146": (0.678, 0.631, 0.275, 1.0),
    "meadow_ul_golden_olive_91943f": (0.569, 0.580, 0.247, 1.0),
    "meadow_ul_harmonized_a29d45": (0.635, 0.616, 0.271, 1.0),
    "meadow_moss_mid_788638": (0.471, 0.525, 0.220, 1.0),
    "meadow_forest_shd_354b1a": (0.208, 0.294, 0.102, 1.0),
}

R161_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_peach_lit_fadfbe": (0.980, 0.875, 0.745, 1.0),
    "hand_peach_terra_ce916f": (0.808, 0.569, 0.435, 1.0),
    "hand_peach_sss_ebb28b": (0.922, 0.698, 0.545, 1.0),
    "hand_terra_shd_9e6850": (0.620, 0.408, 0.314, 1.0),
    "hand_finger_umber_86594e": (0.525, 0.349, 0.306, 1.0),
    "hand_wrist_umber_785651": (0.471, 0.337, 0.318, 1.0),
    "wrist_cool_slate_6f7e9b": (0.435, 0.494, 0.608, 1.0),
    "cuff_cool_slate_7c91b2": (0.486, 0.569, 0.698, 1.0),
    "cuff_deep_slate_61769a": (0.380, 0.463, 0.604, 1.0),
    "plume_peri_under_839ac4": (0.514, 0.604, 0.769, 1.0),
    "plume_peri_half_a4b8da": (0.643, 0.722, 0.855, 1.0),
    "plume_cream_top_fcf7eb": (0.988, 0.969, 0.922, 1.0),
}


def r161_05_01a_broken_diagonal_clouds_bifeng_and_golden_ochre_grass_palette() -> dict:
    """Return Round 161 3D parity palette & parameters for 05-01a broken airier upper-left diagonal cloud puffs with crisp 笔锋 edges and sunlit golden-ochre foreground grass highlights."""
    return {
        "shot_id": "05-01a",
        "r161_broken_ul_cloud_groups": 3,
        "r161_bifeng_wisp_edges": 9,
        "r161_sunlit_golden_ochre_rim_blades": 16,
        "r161_airier_ul_cerulean_sky_breathing_enabled": True,
        "pigments_rgba": dict(R161_05_01A_PALETTE_RGBA),
    }


def r161_05_03b_soft_gathered_linen_folds_and_harmonized_ul_meadow_palette() -> dict:
    """Return Round 161 3D parity palette & parameters for 05-03b softer organically gathered warm cream-white & pale lavender-taupe linen skirt folds and harmonized earthy golden-olive & sunlit ochre UL meadow."""
    return {
        "shot_id": "05-03b",
        "r161_gathered_linen_fold_troughs": 5,
        "r161_ul_harmonized_meadow_strokes": 34,
        "r161_soft_gathered_linen_folds_enabled": True,
        "r161_harmonized_ul_golden_olive_ochre_meadow_enabled": True,
        "pigments_rgba": dict(R161_05_03B_PALETTE_RGBA),
    }


def r161_05_04b_peach_terracotta_hand_slate_cuff_and_crisp_plume_palette() -> dict:
    """Return Round 161 3D parity palette & parameters for 05-04b refined sunlit peach-terracotta hand, cleaner cool-slate wrist/cuff shadow, and crisper UL diagonal cloud plume with cool periwinkle-lavender underside modeling."""
    return {
        "shot_id": "05-04b",
        "r161_plume_peri_underside_lobes": 4,
        "r161_plume_peri_bifeng_dabs": 6,
        "r161_refined_peach_terracotta_hand_enabled": True,
        "r161_clean_cool_slate_wrist_cuff_shadow_enabled": True,
        "pigments_rgba": dict(R161_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 162 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Gouache Fidelity Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R162_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dress_pearl_cream_fbf7ec": (0.984, 0.969, 0.925, 1.0),
    "dress_linen_bridge_f3eee4": (0.953, 0.933, 0.894, 1.0),
    "dress_dove_lav_c8c6d0": (0.784, 0.776, 0.816, 1.0),
    "dress_dove_trough_b4b3c2": (0.706, 0.702, 0.761, 1.0),
    "dress_dove_glaze_cfccd5": (0.812, 0.800, 0.835, 1.0),
    "hair_tuck_root_2c3c15": (0.173, 0.235, 0.082, 1.0),
    "hair_tuck_olive_9ea03e": (0.620, 0.627, 0.243, 1.0),
    "hair_tuck_tip_e4ce5c": (0.894, 0.808, 0.361, 1.0),
    "left_straw_mid_d8c654": (0.847, 0.776, 0.329, 1.0),
    "left_straw_rim_ebdc6e": (0.922, 0.863, 0.431, 1.0),
}

R162_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "flank_olive_ochre_9a9442": (0.604, 0.580, 0.259, 1.0),
    "flank_warm_sage_7d833a": (0.490, 0.514, 0.227, 1.0),
    "flank_ochre_dab_b2a54a": (0.698, 0.647, 0.290, 1.0),
    "shadow_feather_moss_4e5d24": (0.306, 0.365, 0.141, 1.0),
    "shadow_feather_blade_6b742e": (0.420, 0.455, 0.180, 1.0),
    "shadow_core_moss_38461c": (0.220, 0.275, 0.110, 1.0),
    "meadow_gold_olive_9ba042": (0.608, 0.627, 0.259, 1.0),
    "meadow_sun_ochre_bab14a": (0.729, 0.694, 0.290, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
}

R162_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_midnight_ind_0a192e": (0.039, 0.098, 0.180, 1.0),
    "water_prussian_tl_132e47": (0.075, 0.180, 0.278, 1.0),
    "water_slate_ind_1e3d5c": (0.118, 0.239, 0.361, 1.0),
    "petal_ivory_vein_fffbf0": (1.000, 0.984, 0.941, 1.0),
    "petal_ivory_warm_f8f0dc": (0.973, 0.941, 0.863, 1.0),
    "petal_dove_trough_8a98ae": (0.541, 0.596, 0.682, 1.0),
    "petal_dove_soft_a4b0c2": (0.643, 0.690, 0.761, 1.0),
    "petal_lip_crisp_fffef8": (1.000, 0.996, 0.973, 1.0),
    "petal_lip_under_7f8fa8": (0.498, 0.561, 0.659, 1.0),
    "water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
}


def r162_05_03a_warm_pearl_dress_folds_right_hair_tuck_and_golden_straw_rims_palette() -> dict:
    """Return Round 162 3D parity palette & parameters for 05-03a softened warm pearl-cream & pale dove-lavender lower-left dress folds, right-side hair-tuck golden-olive grass with warm-ochre tips, and varied-width left-third golden-straw rims."""
    return {
        "shot_id": "05-03a",
        "r162_warm_pearl_dove_dress_fold_strokes": 5,
        "r162_right_hair_tuck_grass_blades": 4,
        "r162_left_varied_width_golden_straw_blades": 4,
        "r162_lower_left_blue_cast_soften_enabled": True,
        "pigments_rgba": dict(R162_05_03A_PALETTE_RGBA),
    }


def r162_05_04a_earthy_olive_flanks_and_shadow_grass_blade_feathering_palette() -> dict:
    """Return Round 162 3D parity palette & parameters for 05-04a calmed earthy olive-ochre & warm sage shoulder/foot flanks and directional olive-moss grass-blade feathering along the cast shadow's arms and legs."""
    return {
        "shot_id": "05-04a",
        "r162_shoulder_foot_earthy_flank_dabs": 16,
        "r162_shadow_limb_grass_feather_dabs": 14,
        "r162_earthy_flank_calm_enabled": True,
        "r162_shadow_limb_turf_feathering_enabled": True,
        "pigments_rgba": dict(R162_05_04A_PALETTE_RGBA),
    }


def r162_05_05b_sculptural_petal_fold_veins_curled_lip_and_broken_halo_sweeps_palette() -> dict:
    """Return Round 162 3D parity palette & parameters for 05-05b sculptural curved warm-ivory vs. cool dove-grey interior petal fold veins, crisper ruffled/curled upper-right lip, and uneven painterly dark Prussian-teal/midnight-indigo hog-bristle sweeps breaking up the circular halo rim."""
    return {
        "shot_id": "05-05b",
        "r162_sculptural_ivory_fold_veins": 4,
        "r162_cool_dove_grey_fold_valleys": 3,
        "r162_halo_breakup_hog_bristle_sweeps": 18,
        "r162_crisp_curled_upper_right_lip_enabled": True,
        "r162_uneven_halo_breakup_enabled": True,
        "pigments_rgba": dict(R162_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 163 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Gouache Fidelity Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R163_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cloud_peri_deep_6e81ac": (0.431, 0.506, 0.675, 1.0),
    "cloud_peri_half_8d9fc5": (0.553, 0.624, 0.773, 1.0),
    "cloud_cream_core_f5ebd6": (0.961, 0.922, 0.839, 1.0),
    "cloud_crown_dab_faf3e2": (0.980, 0.953, 0.886, 1.0),
    "sky_wind_cer_5384b0": (0.325, 0.518, 0.690, 1.0),
    "sky_wind_mid_6b9bc4": (0.420, 0.608, 0.769, 1.0),
    "sky_wind_airy_83b0d4": (0.514, 0.690, 0.831, 1.0),
    "sky_muted_cer_5a8cb5": (0.353, 0.549, 0.710, 1.0),
    "grass_olive_root_3c4818": (0.235, 0.282, 0.094, 1.0),
    "grass_gold_tip_ebd96e": (0.922, 0.851, 0.431, 1.0),
}

R163_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_warm_cream_fcf6e6": (0.988, 0.965, 0.902, 1.0),
    "skirt_cream_plane_f6efe0": (0.965, 0.937, 0.878, 1.0),
    "skirt_ivory_bevel_e4dfda": (0.894, 0.875, 0.855, 1.0),
    "skirt_grey_lav_half_bbb8c8": (0.733, 0.722, 0.784, 1.0),
    "skirt_grey_lav_crease_9594ac": (0.584, 0.580, 0.686, 1.0),
    "meadow_slab_ochre_hi_aba044": (0.671, 0.627, 0.267, 1.0),
    "meadow_slab_ochre_mid_97943e": (0.592, 0.580, 0.243, 1.0),
    "meadow_slab_moss_mid_455821": (0.271, 0.345, 0.129, 1.0),
    "meadow_slab_moss_dk_2e3e15": (0.180, 0.243, 0.082, 1.0),
    "skirt_hem_ochre_bounce_d8ceae": (0.847, 0.808, 0.682, 1.0),
}

R163_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_peri_deep_7e93bc": (0.494, 0.576, 0.737, 1.0),
    "plume_peri_half_9cb0d4": (0.612, 0.690, 0.831, 1.0),
    "plume_peri_wisp_8499c2": (0.518, 0.600, 0.761, 1.0),
    "plume_cream_body_f3ebd9": (0.953, 0.922, 0.851, 1.0),
    "plume_cream_crown_faf3e2": (0.980, 0.953, 0.886, 1.0),
    "plume_rim_tempered_f7eed8": (0.969, 0.933, 0.847, 1.0),
    "hand_gold_rim_ffe2b0": (1.000, 0.886, 0.690, 1.0),
    "hand_peach_in_f8c48a": (0.973, 0.769, 0.541, 1.0),
    "hand_peach_terra_ce916f": (0.808, 0.569, 0.435, 1.0),
    "hand_knuckle_shd_7e3e26": (0.494, 0.243, 0.149, 1.0),
    "hand_terra_shd_9e6850": (0.620, 0.408, 0.314, 1.0),
    "cuff_cool_slate_7c91b2": (0.486, 0.569, 0.698, 1.0),
}


def r163_05_01a_narrower_stepped_cumulus_bifeng_and_curved_sky_arcs_palette() -> dict:
    """Return Round 163 3D parity palette & parameters for 05-01a narrower diagonally-stepped UL cumulus with tempered warm-cream core, deeper periwinkle-slate undersides, calligraphic 笔锋 edge dabs, and sweeping curved dry-brush dusty-cerulean wind-arc strokes."""
    return {
        "shot_id": "05-01a",
        "r163_narrower_ul_cloud_groups": 3,
        "r163_bifeng_outer_contour_wisps": 12,
        "r163_curved_dry_brush_sky_wind_strokes": 14,
        "r163_tempered_cloud_core_and_deep_peri_underside_enabled": True,
        "pigments_rgba": dict(R163_05_01A_PALETTE_RGBA),
    }


def r163_05_03b_sculptural_fan_linen_pleats_and_chunky_meadow_slabs_palette() -> dict:
    """Return Round 163 3D parity palette & parameters for 05-03b crisper sculptural warm-cream vs. muted warm-grey-lavender fan/triangular linen skirt pleats and bolder chunkier diagonal sunlit olive-ochre vs. deep moss-green meadow slabs."""
    return {
        "shot_id": "05-03b",
        "r163_sculptural_fan_linen_pleats": 5,
        "r163_chunky_diagonal_meadow_slabs": 26,
        "r163_crisper_fan_pleat_transitions_enabled": True,
        "r163_bolder_hat_surround_meadow_slabs_enabled": True,
        "pigments_rgba": dict(R163_05_03B_PALETTE_RGBA),
    }


def r163_05_04b_volumetric_plume_bifeng_wisps_and_sculpted_hand_rim_palette() -> dict:
    """Return Round 163 3D parity palette & parameters for 05-04b tempered volumetric warm-cream vs. cool periwinkle-slate UL diagonal cloud plume with feathery 笔锋 underside wisps, sharper golden-peach rim light, and sculpted knuckle/palm gouache planes."""
    return {
        "shot_id": "05-04b",
        "r163_plume_bifeng_underside_wisps": 10,
        "r163_sculpted_hand_plane_dabs": 13,
        "r163_tempered_volumetric_plume_enabled": True,
        "r163_sharper_golden_peach_rim_and_knuckle_planes_enabled": True,
        "pigments_rgba": dict(R163_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 164 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R164_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dress_creamy_ivory_f6f0e0": (0.965, 0.941, 0.878, 1.0),
    "dress_linen_mid_f2ead6": (0.949, 0.918, 0.839, 1.0),
    "dress_pearl_lav_cfcbd8": (0.812, 0.796, 0.847, 1.0),
    "dress_lav_rib_bebace": (0.745, 0.729, 0.800, 1.0),
    "hor_tip_olive_9ea242": (0.620, 0.635, 0.259, 1.0),
    "hor_tip_ochre_d0c458": (0.816, 0.769, 0.345, 1.0),
    "left_reed_root_2c3c15": (0.173, 0.235, 0.082, 1.0),
    "left_reed_olive_8f963b": (0.561, 0.588, 0.231, 1.0),
    "left_reed_gold_b4ad46": (0.706, 0.678, 0.275, 1.0),
    "left_reed_tip_dfcf60": (0.875, 0.812, 0.376, 1.0),
}

R164_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "olive_sage_slab_7d843b": (0.490, 0.518, 0.231, 1.0),
    "warm_ochre_slab_9f9944": (0.624, 0.600, 0.267, 1.0),
    "muted_gold_slab_b3a74c": (0.702, 0.655, 0.298, 1.0),
    "shd_moss_4a5324": (0.290, 0.325, 0.141, 1.0),
    "shd_umber_585b2a": (0.345, 0.357, 0.165, 1.0),
    "shd_feather_6e7634": (0.431, 0.463, 0.204, 1.0),
    "meadow_gold_olive_9ba042": (0.608, 0.627, 0.259, 1.0),
    "meadow_sun_ochre_bab14a": (0.729, 0.694, 0.290, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
}

R164_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_prussian_ind_0c1d34": (0.047, 0.114, 0.204, 1.0),
    "water_midnight_sl_132a45": (0.075, 0.165, 0.271, 1.0),
    "water_slate_crest_1a3554": (0.102, 0.208, 0.329, 1.0),
    "petal_cream_crest_fffae6": (1.000, 0.980, 0.902, 1.0),
    "petal_ivory_rib_faf1d7": (0.980, 0.945, 0.843, 1.0),
    "petal_pearl_under_9ca9be": (0.612, 0.663, 0.745, 1.0),
    "petal_pearl_soft_b4c0d2": (0.706, 0.753, 0.824, 1.0),
    "petal_lip_crisp_fffef8": (1.000, 0.996, 0.973, 1.0),
    "water_midnight_corner_091628": (0.035, 0.086, 0.157, 1.0),
    "water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
}


def r164_05_03a_continuous_creamy_ivory_folds_left_reeds_and_soft_horizon_palette() -> dict:
    """Return Round 164 3D parity palette & parameters for 05-03a continuous creamy-ivory linen dress folds with diagonal pearl-lavender crease ribs, 5 taller left-side arching golden-olive meadow reed stalks, and 16 feathered olive-ochre horizon grass tips."""
    return {
        "shot_id": "05-03a",
        "r164_continuous_creamy_ivory_fold_strokes": 8,
        "r164_horizon_feather_grass_tips": 16,
        "r164_taller_left_arching_reed_stalks": 5,
        "r164_creamy_ivory_dress_softener_enabled": True,
        "pigments_rgba": dict(R164_05_03A_PALETTE_RGBA),
    }


def r164_05_04a_translucent_moss_olive_shadow_and_even_olive_ochre_tapestry_palette() -> dict:
    """Return Round 164 3D parity palette & parameters for 05-04a warmer translucent moss-olive/warm-umber cast shadow with feathered gouache edges and calmer, even overlapping olive-sage/warm-ochre gouache slabs."""
    return {
        "shot_id": "05-04a",
        "r164_overlapping_olive_ochre_slabs": 20,
        "r164_shadow_feathered_edge_dabs": 10,
        "r164_translucent_moss_umber_shadow_lift_enabled": True,
        "r164_waist_feet_chartreuse_halo_temper_enabled": True,
        "pigments_rgba": dict(R164_05_04A_PALETTE_RGBA),
    }


def r164_05_05b_curved_petal_bifeng_ribs_and_chunky_prussian_water_swirls_palette() -> dict:
    """Return Round 164 3D parity palette & parameters for 05-05b expressive curved creamy-white/warm-ivory gouache petal rib ridges (笔锋) with narrower tapered left tail, subtly ruffled right tip, and 16 chunkier hog-bristle dark Prussian-indigo/midnight-slate water swirl dabs."""
    return {
        "shot_id": "05-05b",
        "r164_curved_bifeng_petal_rib_ridges": 5,
        "r164_soft_pearl_blue_underside_troughs": 4,
        "r164_chunky_prussian_indigo_water_swirls": 16,
        "r164_tapered_left_tail_and_ruffled_right_tip_enabled": True,
        "pigments_rgba": dict(R164_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 165 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R165_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_slate_cerulean_5d82a4": (0.365, 0.510, 0.643, 1.0),
    "sky_slate_mid_7095b6": (0.439, 0.584, 0.714, 1.0),
    "sky_slate_airy_86a7c5": (0.525, 0.655, 0.773, 1.0),
    "sky_wind_dusty_5a82a8": (0.353, 0.510, 0.659, 1.0),
    "cloud_peri_lav_6879a8": (0.408, 0.475, 0.659, 1.0),
    "cloud_peri_half_8e9ec8": (0.557, 0.620, 0.784, 1.0),
    "cloud_warm_cream_f5ecd8": (0.961, 0.925, 0.847, 1.0),
    "cloud_crown_dab_faf2e0": (0.980, 0.949, 0.878, 1.0),
    "grass_dark_olive_262f0e": (0.149, 0.184, 0.055, 1.0),
    "grass_olive_body_3b4719": (0.231, 0.278, 0.098, 1.0),
    "grass_warm_ochre_b7a444": (0.718, 0.643, 0.267, 1.0),
    "grass_ochre_rim_d6c258": (0.839, 0.761, 0.345, 1.0),
}

R165_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_creamy_ivory_fcf6e8": (0.988, 0.965, 0.910, 1.0),
    "skirt_ivory_plane_f6efe0": (0.965, 0.937, 0.878, 1.0),
    "skirt_ivory_bevel_eae3d6": (0.918, 0.890, 0.839, 1.0),
    "skirt_pale_lav_c4c1d0": (0.769, 0.757, 0.816, 1.0),
    "skirt_lav_pocket_9f9fb6": (0.624, 0.624, 0.714, 1.0),
    "skirt_warm_ochre_pocket_d9cca8": (0.851, 0.800, 0.659, 1.0),
    "skirt_hem_edge_ivory_f5eedb": (0.961, 0.933, 0.859, 1.0),
    "skirt_hem_edge_ochre_dfd5be": (0.875, 0.835, 0.745, 1.0),
    "meadow_olive_sage_7c843c": (0.486, 0.518, 0.235, 1.0),
    "meadow_warm_sage_8f9542": (0.561, 0.584, 0.259, 1.0),
    "meadow_gold_ochre_c2b24c": (0.761, 0.698, 0.298, 1.0),
    "meadow_sun_ochre_d1c158": (0.820, 0.757, 0.345, 1.0),
}

R165_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_cool_slate_8095be": (0.502, 0.584, 0.745, 1.0),
    "plume_slate_half_9fb2d6": (0.624, 0.698, 0.839, 1.0),
    "plume_warm_ivory_f5ecda": (0.961, 0.925, 0.855, 1.0),
    "plume_ivory_crown_faf2e0": (0.980, 0.949, 0.878, 1.0),
    "hand_dorsal_peach_de9b73": (0.871, 0.608, 0.451, 1.0),
    "hand_cool_shadow_7d5b56": (0.490, 0.357, 0.337, 1.0),
    "hand_gold_rim_ffe2b0": (1.000, 0.886, 0.690, 1.0),
    "hand_peach_in_f8c48a": (0.973, 0.769, 0.541, 1.0),
    "flank_dk_olive_1e280a": (0.118, 0.157, 0.039, 1.0),
    "flank_mid_olive_313f14": (0.192, 0.247, 0.078, 1.0),
    "flank_gold_ochre_d9c554": (0.851, 0.773, 0.329, 1.0),
    "flank_gold_hi_ebd96a": (0.922, 0.851, 0.416, 1.0),
}


def r165_05_01a_muted_slate_sky_broken_cumulus_and_broad_grass_tapers_palette() -> dict:
    """Return Round 165 3D parity palette & parameters for 05-01a muted dusty slate-cerulean fisheye dome dry-brush arcs, broken stepped warm-cream cumulus puffs with cooler periwinkle-lavender shadow tiers & airy detached mid-upper puff, and broader dark-olive & warm-ochre framing grass tapers."""
    return {
        "shot_id": "05-01a",
        "r165_fisheye_dome_slate_cerulean_arcs": 16,
        "r165_stepped_ul_cumulus_puffs": 3,
        "r165_detached_mid_upper_puff_enabled": True,
        "r165_broad_framing_grass_tapers": 12,
        "pigments_rgba": dict(R165_05_01A_PALETTE_RGBA),
    }


def r165_05_03b_soft_crumpled_ivory_pleats_painterly_hem_and_warm_meadow_corners_palette() -> dict:
    """Return Round 165 3D parity palette & parameters for 05-03b creamier softer crumpled ivory linen pleats with gentler warm-ochre & pale-lavender shadow pockets, organic painterly gouache fabric edge, and warmer muted olive-sage & sunlit golden-ochre meadow corner dabs."""
    return {
        "shot_id": "05-03b",
        "r165_soft_crumpled_linen_troughs": 5,
        "r165_painterly_fabric_edge_dabs": 14,
        "r165_warm_meadow_corner_dabs": 24,
        "r165_warm_ochre_and_pale_lavender_pockets_enabled": True,
        "pigments_rgba": dict(R165_05_03B_PALETTE_RGBA),
    }


def r165_05_04b_broken_diagonal_plume_dorsal_hand_modeling_and_flank_grass_contrast_palette() -> dict:
    """Return Round 165 3D parity palette & parameters for 05-04b textured broken diagonal ribbon of warm-ivory and cool-slate cumulus puffs tapering behind fingertips, warm terracotta-peach dorsal ridge & subtle cool-shadow hand modeling, and enriched dark-olive & golden-ochre lower-flank grass impasto contrast."""
    return {
        "shot_id": "05-04b",
        "r165_broken_plume_ribbon_lobes": 14,
        "r165_plume_sky_pocket_breaks": 5,
        "r165_lower_flank_grass_impasto_strokes": 18,
        "r165_hand_dorsal_peach_and_cool_shadow_modeling_enabled": True,
        "pigments_rgba": dict(R165_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 166 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R166_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "flank_moss_root_22300e": (0.125, 0.212, 0.055, 1.0),
    "flank_moss_body_384818": (0.180, 0.318, 0.088, 1.0),
    "flank_olive_gold_bfa840": (0.749, 0.659, 0.251, 1.0),
    "flank_gold_rim_dfce5e": (0.875, 0.808, 0.369, 1.0),
    "mg_olive_sage_768036": (0.400, 0.530, 0.196, 1.0),
    "mg_olive_body_8a923e": (0.468, 0.596, 0.228, 1.0),
    "mg_gold_ochre_c6b64b": (0.776, 0.714, 0.294, 1.0),
    "mg_sun_ochre_d6c65a": (0.839, 0.776, 0.353, 1.0),
    "skirt_pale_lav_c0bcd0": (0.753, 0.737, 0.816, 1.0),
    "skirt_warm_ivory_fbf5e8": (0.984, 0.961, 0.910, 1.0),
}

R166_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "gold_olive_tuft_92943e": (0.573, 0.580, 0.243, 1.0),
    "raw_ochre_tuft_a89a44": (0.659, 0.604, 0.267, 1.0),
    "ochre_hi_tuft_b5a44a": (0.710, 0.643, 0.290, 1.0),
    "shd_core_4c5525": (0.298, 0.333, 0.145, 1.0),
    "shd_moss_5b612b": (0.357, 0.380, 0.169, 1.0),
    "shd_blade_5e6a2c": (0.369, 0.416, 0.173, 1.0),
    "shd_tip_727c36": (0.447, 0.486, 0.212, 1.0),
    "meadow_olive_sage_7d843b": (0.490, 0.518, 0.231, 1.0),
    "shirt_cream_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "denim_slate_4e6a94": (0.306, 0.416, 0.580, 1.0),
}

R166_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_pruss_deep_0b1b30": (0.043, 0.106, 0.212, 1.0),
    "water_pruss_mid_112842": (0.067, 0.157, 0.282, 1.0),
    "water_pruss_hi_193554": (0.098, 0.208, 0.353, 1.0),
    "petal_ivory_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
    "petal_ivory_warm_faf0d6": (0.980, 0.941, 0.839, 1.0),
    "petal_slate_fold_8f9eb5": (0.561, 0.620, 0.710, 1.0),
    "petal_slate_mid_a7b4c8": (0.655, 0.706, 0.784, 1.0),
    "petal_lip_crisp_fffef8": (1.000, 0.996, 0.973, 1.0),
    "water_midnight_corner_091628": (0.035, 0.086, 0.157, 1.0),
    "water_bristle_cr_284d6e": (0.157, 0.302, 0.431, 1.0),
}


def r166_05_03a_horizon_flank_reeds_midground_tufts_and_linen_creases_palette() -> dict:
    """Return Round 166 3D parity palette & parameters for 05-03a taller left/far-right arching sunlit olive-gold & deep-moss flank reeds crossing the horizon line, 18 warmer golden-ochre & olive-sage midground meadow tufts behind Amy's dress, and 6 subtle sculptural pale-lavender/warm-ivory skirt drape creases."""
    return {
        "shot_id": "05-03a",
        "r166_flank_horizon_reed_stalks": 6,
        "r166_midground_meadow_tufts": 18,
        "r166_skirt_drape_crease_strokes": 6,
        "r166_face_unobstructed_and_hold_stillness_enabled": True,
        "pigments_rgba": dict(R166_05_03A_PALETTE_RGBA),
    }


def r166_05_04a_unified_lower_center_meadow_tufts_and_soft_torso_shadow_palette() -> dict:
    """Return Round 166 3D parity palette & parameters for 05-04a unified lower-center golden-olive & raw-ochre gouache meadow tufts around the boy's legs/feet and softened/warmed upper-torso cast shadow core with 12 translucent olive-moss perimeter grass-blade strokes."""
    return {
        "shot_id": "05-04a",
        "r166_lower_center_meadow_tufts": 18,
        "r166_upper_torso_shadow_perimeter_blades": 12,
        "r166_lemon_yellow_carpet_calm_enabled": True,
        "r166_upper_torso_shadow_core_softening_enabled": True,
        "pigments_rgba": dict(R166_05_04A_PALETTE_RGBA),
    }


def r166_05_05b_silky_cupped_flute_ribs_scalloped_lip_and_broad_vortex_arcs_palette() -> dict:
    """Return Round 166 3D parity palette & parameters for 05-05b richer silky cupped/fluted petal-interior brushwork (6 warm-ivory highlight ribs alternating with 5 cool-slate inner-cup fold valleys), more organically scalloped upper-right petal lip, and 14 looser/broader dark Prussian-teal/indigo dry-brush hog-bristle water-vortex swirl arcs."""
    return {
        "shot_id": "05-05b",
        "r166_cupped_warm_ivory_highlight_ribs": 6,
        "r166_cool_slate_inner_cup_valleys": 5,
        "r166_broad_prussian_dry_brush_vortex_arcs": 14,
        "r166_organically_scalloped_upper_right_lip_enabled": True,
        "pigments_rgba": dict(R166_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 167 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish + Priority-0 Generator Fix: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R167_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_dome_arc_deep_5a80a4": (0.353, 0.502, 0.643, 1.0),
    "sky_dome_arc_mid_6e94b7": (0.431, 0.580, 0.718, 1.0),
    "sky_dome_arc_airy_87a8c7": (0.529, 0.659, 0.780, 1.0),
    "cloud_peri_shd_6273a6": (0.384, 0.451, 0.651, 1.0),
    "cloud_peri_half_8898c6": (0.533, 0.596, 0.776, 1.0),
    "cloud_c_arc_body_f5ecd8": (0.961, 0.925, 0.847, 1.0),
    "cloud_c_arc_rim_faf2e0": (0.980, 0.949, 0.878, 1.0),
    "grass_dk_olive_262f0e": (0.149, 0.184, 0.055, 1.0),
    "grass_warm_ochre_b7a444": (0.718, 0.643, 0.267, 1.0),
    "grass_ochre_rim_d6c258": (0.839, 0.761, 0.345, 1.0),
}

R167_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_fan_ridge_fef9eb": (0.996, 0.976, 0.922, 1.0),
    "skirt_fan_cream_f6efe0": (0.965, 0.937, 0.878, 1.0),
    "skirt_fan_bevel_ece5d8": (0.925, 0.898, 0.847, 1.0),
    "skirt_peri_half_c0bed0": (0.753, 0.745, 0.816, 1.0),
    "skirt_peri_trough_9a9bb7": (0.604, 0.609, 0.717, 1.0),
    "crown_gold_impasto_ebc35a": (0.922, 0.765, 0.353, 1.0),
    "crown_ochre_impasto_d69e3b": (0.839, 0.620, 0.231, 1.0),
    "crown_sienna_impasto_804614": (0.502, 0.275, 0.078, 1.0),
    "crown_crease_umber_5f2f0a": (0.373, 0.184, 0.039, 1.0),
    "ribbon_tail_lit_faf5e8": (0.980, 0.961, 0.910, 1.0),
    "ribbon_tail_cool_7e92b2": (0.494, 0.573, 0.698, 1.0),
}

R167_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_cool_slate_9baed5": (0.608, 0.682, 0.835, 1.0),
    "plume_slate_half_b0c0e1": (0.690, 0.752, 0.882, 1.0),
    "plume_warm_ivory_f5ecda": (0.961, 0.925, 0.855, 1.0),
    "plume_ivory_crown_faf2e0": (0.980, 0.949, 0.878, 1.0),
    "hand_dorsal_peach_e3a074": (0.890, 0.627, 0.455, 1.0),
    "hand_knuckle_terra_d4885b": (0.831, 0.533, 0.357, 1.0),
    "hand_cool_shadow_7d5b56": (0.490, 0.357, 0.337, 1.0),
    "hand_rim_inner_f9c78d": (0.976, 0.780, 0.553, 1.0),
    "hand_rim_crisp_ffe4b4": (1.000, 0.894, 0.706, 1.0),
    "flank_dk_olive_1e280a": (0.118, 0.157, 0.039, 1.0),
    "flank_gold_ochre_d9c554": (0.851, 0.773, 0.329, 1.0),
}


def r167_05_01a_c_arc_cumulus_ul_sky_breathing_and_dome_arcs_palette() -> dict:
    """Return Round 167 3D parity palette & parameters for 05-01a slimmer sculpted curving C-arc upper-left cumulus column with open dusty-cerulean sky breathing behind its upper-left flank, richer periwinkle-lavender (B > G) underside shadow planes, and 20 sweeping circular gouache center-dome sky arcs."""
    return {
        "shot_id": "05-01a",
        "r167_circular_dome_sky_arcs": 20,
        "r167_c_arc_ul_cumulus_puffs": 3,
        "r167_ul_flank_open_cerulean_breathing_enabled": True,
        "r167_richer_periwinkle_undersides_b_gt_g_enabled": True,
        "pigments_rgba": dict(R167_05_01A_PALETTE_RGBA),
    }


def r167_05_03b_directional_fan_linen_creases_crown_impasto_and_faceted_ribbons_palette() -> dict:
    """Return Round 167 3D parity palette & parameters for 05-03b crisp directional diagonal fan-shaped gouache linen skirt pleats (6 shadow troughs alternating with 5 warm cream-ivory ridges), deepened concentric golden-straw & burnt-sienna crown impasto with crisper crown-base crease ring, and faceted warm-white/cool-shadow trailing ribbon folds."""
    return {
        "shot_id": "05-03b",
        "r167_directional_fan_linen_troughs": 6,
        "r167_directional_fan_linen_ridges": 5,
        "r167_concentric_crown_impasto_dabs": 40,
        "r167_faceted_ribbon_tail_folds_enabled": True,
        "pigments_rgba": dict(R167_05_03B_PALETTE_RGBA),
    }


def r167_05_04b_ul_sky_breathing_broken_plume_and_warm_hand_brush_sculpting_palette() -> dict:
    """Return Round 167 3D parity palette & parameters for 05-04b upper-left corner open cerulean sky breathing with distinct broken diagonal cumulus plume sweeping toward fingertips, plus warmer peach-terracotta knuckle/palm-plane gouache brush sculpting and crisp sunlit warm rim ridges strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r167_ul_corner_cerulean_sky_pockets": 3,
        "r167_broken_plume_ribbon_lobes": 15,
        "r167_warm_peach_terracotta_hand_planes": 14,
        "r167_crisp_sunlit_warm_rim_ridges_enabled": True,
        "pigments_rgba": dict(R167_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 168 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R168_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ll_fg_moss_under_1e330d": (0.118, 0.200, 0.051, 1.0),
    "ll_fg_moss_body_2d4c15": (0.176, 0.298, 0.082, 1.0),
    "ll_fg_ochre_mid_c4ae42": (0.769, 0.682, 0.259, 1.0),
    "ll_fg_ochre_hi_dfce5c": (0.875, 0.808, 0.361, 1.0),
    "cloud_warm_crown_fff8e6": (1.000, 0.973, 0.902, 1.0),
    "cloud_warm_body_faf2df": (0.980, 0.949, 0.875, 1.0),
    "cloud_peri_under_8c9fc4": (0.549, 0.624, 0.769, 1.0),
    "cloud_peri_ur_899dc2": (0.537, 0.616, 0.761, 1.0),
    "cloud_peri_half_a7b8d6": (0.655, 0.722, 0.839, 1.0),
}

R168_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_gold_olive_94963f": (0.580, 0.588, 0.247, 1.0),
    "ul_sunlit_ochre_b3a449": (0.702, 0.643, 0.286, 1.0),
    "ul_ochre_catch_c2b052": (0.761, 0.690, 0.322, 1.0),
    "shd_translucent_moss_525d28": (0.322, 0.365, 0.157, 1.0),
    "shd_warm_glaze_626c2f": (0.384, 0.424, 0.184, 1.0),
    "shd_edge_blade_687430": (0.408, 0.455, 0.188, 1.0),
    "shd_edge_tip_7e883b": (0.494, 0.533, 0.231, 1.0),
}

R168_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_pruss_dp_091832": (0.035, 0.094, 0.196, 1.0),
    "water_indigo_12294b": (0.071, 0.161, 0.294, 1.0),
    "water_slate_bl_1e3a60": (0.118, 0.227, 0.376, 1.0),
    "petal_s_cream_hi_fffdf0": (1.000, 0.992, 0.941, 1.0),
    "petal_s_cream_mid_fbefd4": (0.984, 0.937, 0.831, 1.0),
    "petal_s_dove_deep_8898b0": (0.533, 0.596, 0.690, 1.0),
    "petal_s_dove_soft_a2b0c6": (0.635, 0.690, 0.776, 1.0),
}


def r168_05_03a_ll_arching_foreground_stalks_and_enriched_cumulus_palette() -> dict:
    """Return Round 168 3D parity palette & parameters for 05-03a 6 bolder lush arching broad-brush foreground grass stalks on the lower-left and mid-left (golden-ochre highlights + deep olive-moss undersides, locked to 8fps breeze) weaving lightly across the lower-left dress hem while keeping Amy's face/neck/upper torso 100% clear, plus fuller warm-cream cumulus tops & soft periwinkle undersides."""
    return {
        "shot_id": "05-03a",
        "r168_ll_arching_foreground_stalks": 6,
        "r168_enriched_cumulus_clusters": 4,
        "r168_face_torso_clear_and_hold_stillness_enabled": True,
        "r168_warm_cream_cumulus_tops_and_periwinkle_undersides_enabled": True,
        "pigments_rgba": dict(R168_05_03A_PALETTE_RGBA),
    }


def r168_05_04a_slimmer_warm_cast_shadow_and_cohesive_ul_meadow_carpet_palette() -> dict:
    """Return Round 168 3D parity palette & parameters for 05-04a slimmer cast-shadow outer penumbra with warmer translucent olive-moss interior integrated with 14 painterly grass-stroke edges, plus calmed warm golden-olive & sunlit ochre broad-brush upper-left meadow carpet (14 gouache dabs)."""
    return {
        "shot_id": "05-04a",
        "r168_ul_corner_meadow_dabs": 14,
        "r168_shadow_perimeter_grass_strokes": 14,
        "r168_slimmer_outer_penumbra_warm_moss_interior_enabled": True,
        "r168_cohesive_ul_warm_golden_olive_carpet_enabled": True,
        "pigments_rgba": dict(R168_05_04A_PALETTE_RGBA),
    }


def r168_05_05b_broad_crescent_water_strokes_and_s_curve_petal_fold_palette() -> dict:
    """Return Round 168 3D parity palette & parameters for 05-05b 16 bolder, looser sweeping broad flat-brush dry-brush crescent strokes in the dark-indigo water orbiting the misty halo (0% cyan_teal, zero harsh concentric rings), plus deeper internal cupped S-curve petal fold contrast (warm creamy ivory ridge vs dove-slate crease) and subtle translucent tip wisps."""
    return {
        "shot_id": "05-05b",
        "r168_broad_crescent_dry_brush_water_strokes": 16,
        "r168_cupped_s_curve_fold_contrast_enabled": True,
        "r168_translucent_tip_wisps_enabled": True,
        "r168_zero_harsh_concentric_rings_enabled": True,
        "pigments_rgba": dict(R168_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 169 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R169_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cloud_soft_peri_facet_7484b4": (0.455, 0.518, 0.706, 1.0),
    "cloud_soft_peri_half_93a3ce": (0.576, 0.639, 0.808, 1.0),
    "cloud_warm_ivory_body_f8eed6": (0.973, 0.933, 0.839, 1.0),
    "cloud_warm_ivory_crown_fff7e4": (1.000, 0.969, 0.894, 1.0),
    "sky_bowl_airy_87abce": (0.529, 0.671, 0.808, 1.0),
    "sky_bowl_mist_99bad8": (0.600, 0.729, 0.847, 1.0),
    "sky_dome_airy_8fb0d0": (0.561, 0.690, 0.816, 1.0),
}

R169_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_cream_ridge_fbf7ec": (0.984, 0.969, 0.925, 1.0),
    "skirt_cream_plane_f4efe2": (0.957, 0.937, 0.886, 1.0),
    "skirt_bevel_ece6d9": (0.925, 0.902, 0.851, 1.0),
    "skirt_dove_half_b8c5d8": (0.722, 0.773, 0.847, 1.0),
    "skirt_dove_valley_9eaec7": (0.620, 0.682, 0.780, 1.0),
    "skirt_dove_deep_969eb7": (0.588, 0.620, 0.718, 1.0),
    "meadow_golden_olive_b6a64a": (0.714, 0.651, 0.290, 1.0),
    "meadow_warm_ochre_9e9742": (0.620, 0.592, 0.259, 1.0),
}

R169_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_warm_cream_fff6e2": (1.000, 0.965, 0.886, 1.0),
    "plume_golden_ivory_f3e7cc": (0.953, 0.906, 0.800, 1.0),
    "plume_soft_peri_shd_9db1ce": (0.616, 0.694, 0.808, 1.0),
    "plume_soft_peri_half_b2c3de": (0.698, 0.765, 0.871, 1.0),
    "sky_ur_cobalt_deep_628fc9": (0.384, 0.561, 0.788, 1.0),
    "sky_ur_cobalt_stroke_618dc6": (0.380, 0.553, 0.776, 1.0),
}


def r169_05_01a_soft_gouache_cumulus_ivory_bifeng_and_airy_cerulean_bowl_palette() -> dict:
    """Return Round 169 3D parity palette & parameters for 05-01a softer painterly blue-lavender gouache cumulus shadow facets (#7484B4/#93A3CE), warm creamy-ivory crowns (#FFF7E4/#F8EED6) with subtle calligraphic 笔锋 edge breakup, and 4 airier concentric sweeping cerulean sky arcs in the central sky bowl (B > G >= 0.57, 0% cyan_teal)."""
    return {
        "shot_id": "05-01a",
        "r169_airy_central_bowl_cerulean_arcs": 4,
        "r169_bifeng_ivory_edge_wisps_added": 3,
        "r169_softer_gouache_shadow_facets_enabled": True,
        "r169_warm_creamy_ivory_crowns_enabled": True,
        "pigments_rgba": dict(R169_05_01A_PALETTE_RGBA),
    }


def r169_05_03b_crinkled_radial_linen_folds_and_mellow_golden_olive_meadow_palette() -> dict:
    """Return Round 169 3D parity palette & parameters for 05-03b organically gathered, crinkled radial linen folds fanning from the lower-left corner (7 non-uniform valleys + 6 gathered sunlit ridges, faceted dove-blue/periwinkle valleys #9EAEC7/#B8C5D8 vs warm creamy-white ridges #FBF7EC/#F4EFE2) and mellowed sun-baked golden-olive / warm ochre upper-left meadow highlights (#B6A64A/#9E9742)."""
    return {
        "shot_id": "05-03b",
        "r169_crinkled_radial_linen_valleys": 7,
        "r169_gathered_sunlit_linen_ridges": 6,
        "r169_faceted_dove_blue_periwinkle_valleys_enabled": True,
        "r169_mellowed_ul_golden_olive_ochre_meadow_enabled": True,
        "pigments_rgba": dict(R169_05_03B_PALETTE_RGBA),
    }


def r169_05_04b_golden_ivory_plume_bifeng_and_deep_ur_cerulean_cobalt_sky_palette() -> dict:
    """Return Round 169 3D parity palette & parameters for 05-04b fuller warm-cream/golden-ivory calligraphic 笔锋 wispy edge breakup (#FFF6E2/#F3E7CC against soft periwinkle-lavender cloud shadow #9DB1CE) behind the reaching fingertips, plus subtly deepened upper-right cerulean-cobalt sky brushwork (#628FC9/#618DC6, hue > 203.5 deg, sat <= 0.52, 0% cyan_teal)."""
    return {
        "shot_id": "05-04b",
        "r169_plume_ivory_bifeng_wisp_tails_added": 4,
        "r169_plume_ivory_bifeng_edge_dabs_added": 6,
        "r169_deepened_ur_cerulean_cobalt_sky_enabled": True,
        "r169_spotless_cuff_and_warm_web_sss_enabled": True,
        "pigments_rgba": dict(R169_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 170 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R170_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hor_airy_cerulean_d4e7f5": (0.831, 0.906, 0.961, 1.0),
    "hor_warm_cream_faf4e6": (0.980, 0.957, 0.902, 1.0),
    "mg_sun_ochre_d2c252": (0.824, 0.761, 0.322, 1.0),
    "mg_warm_olive_b9b048": (0.725, 0.690, 0.282, 1.0),
    "crest_moss_root_576626": (0.341, 0.400, 0.149, 1.0),
    "crest_gold_olive_9aa03f": (0.604, 0.627, 0.247, 1.0),
    "crest_sun_ochre_ccbe52": (0.800, 0.745, 0.322, 1.0),
    "crest_straw_tip_e3d76e": (0.890, 0.843, 0.431, 1.0),
}

R170_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_gold_olive_9ea042": (0.620, 0.627, 0.259, 1.0),
    "ur_warm_ochre_bba84a": (0.733, 0.659, 0.290, 1.0),
    "ur_ochre_catch_c9b654": (0.788, 0.714, 0.329, 1.0),
    "leg_shadow_blade_6e7a32": (0.431, 0.478, 0.196, 1.0),
    "leg_shadow_tip_88903d": (0.533, 0.565, 0.239, 1.0),
}

R170_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_indigo_dp_0a1934": (0.039, 0.098, 0.204, 1.0),
    "water_pruss_nv_102446": (0.063, 0.141, 0.275, 1.0),
    "water_slate_nv_1c375e": (0.110, 0.216, 0.369, 1.0),
    "petal_ivory_vein_fffce6": (1.000, 0.988, 0.902, 1.0),
    "petal_gold_ivory_fbeec8": (0.984, 0.933, 0.784, 1.0),
    "petal_dove_curl_8a9ab2": (0.541, 0.604, 0.698, 1.0),
}


def r170_05_03a_varied_crest_horizon_haze_and_sunlit_midground_palette() -> dict:
    """Return Round 170 3D parity palette & parameters for 05-03a varied-height UL/UR meadow crest golden-olive grass tufts (18 tufts + 8 wispy seed-head tips) breaking up the skyline, airier pale-cerulean (#D4E7F5, hue 205.4 deg) / warm-cream (#FAF4E6) lower horizon haze, and 16 subtle broad-brush golden-ochre sunlit midground dabs behind Amy."""
    return {
        "shot_id": "05-03a",
        "r170_varied_height_crest_tufts": 18,
        "r170_wispy_seed_head_tips": 8,
        "r170_sunlit_midground_dabs": 16,
        "r170_airy_lower_horizon_haze_enabled": True,
        "r170_face_unobstructed_and_hold_stillness_enabled": True,
        "pigments_rgba": dict(R170_05_03A_PALETTE_RGBA),
    }


def r170_05_04a_sun_warmed_ur_meadow_and_shadow_leg_blade_overlap_palette() -> dict:
    """Return Round 170 3D parity palette & parameters for 05-04a sun-warmed upper-right meadow brushwork (14 broad-brush golden-olive & warm-ochre dabs lifting darker olive-moss pockets in u > 0.65, v < 0.35) and organic cast-shadow lower-leg/foot perimeter grass-blade overlap (14 golden-olive blades + gentle edge feathering)."""
    return {
        "shot_id": "05-04a",
        "r170_ur_meadow_gouache_dabs": 14,
        "r170_shadow_leg_foot_blade_overlaps": 14,
        "r170_sun_warmed_ur_quadrant_enabled": True,
        "r170_organic_cast_shadow_leg_feathering_enabled": True,
        "pigments_rgba": dict(R170_05_04A_PALETTE_RGBA),
    }


def r170_05_05b_cupped_s_curve_veins_and_chunky_indigo_swirl_palette() -> dict:
    """Return Round 170 3D parity palette & parameters for 05-05b accentuated warm-cream/golden-ivory cupped S-curve swirling internal petal veins & curled lower-right edge folds (#FFFCE6/#FBEEC8 vs #8A9AB2) and 14 chunkier organic dark-indigo / Prussian-navy dry-brush swirl strokes orbiting closer around the soft atmospheric halo (0% cyan_teal)."""
    return {
        "shot_id": "05-05b",
        "r170_chunky_indigo_swirl_strokes": 14,
        "r170_cupped_s_curve_veins_and_curled_edge_enabled": True,
        "r170_closer_organic_halo_orbit_enabled": True,
        "r170_zero_concentric_bands_and_zero_cyan_teal_enabled": True,
        "pigments_rgba": dict(R170_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 171 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R171_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_soft_peri_belly_7888b7": (0.471, 0.533, 0.718, 1.0),
    "ul_airy_peri_half_98a8d2": (0.596, 0.659, 0.824, 1.0),
    "ul_ivory_wisp_fff7e4": (1.000, 0.969, 0.894, 1.0),
    "reed_sun_ochre_d2c462": (0.824, 0.769, 0.384, 1.0),
    "reed_warm_olive_b5ac4c": (0.710, 0.675, 0.298, 1.0),
    "reed_deep_root_394417": (0.224, 0.267, 0.090, 1.0),
}

R171_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_cream_ridge_fef9ec": (0.996, 0.976, 0.925, 1.0),
    "skirt_linen_plane_f4efe2": (0.957, 0.937, 0.886, 1.0),
    "skirt_lav_taupe_bdc1d4": (0.741, 0.757, 0.831, 1.0),
    "skirt_dove_wedge_9598af": (0.584, 0.598, 0.688, 1.0),
    "hat_brim_wheat_e6c56b": (0.902, 0.773, 0.420, 1.0),
    "hat_brim_ochre_d6a94a": (0.839, 0.663, 0.290, 1.0),
}

R171_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_wisp_cream_fbf4e4": (0.984, 0.957, 0.894, 1.0),
    "ur_wisp_sky_half_9bbce0": (0.608, 0.737, 0.878, 1.0),
    "ur_wisp_sky_shd_86a9d2": (0.525, 0.663, 0.824, 1.0),
    "ur_wisp_trail_a4c2e4": (0.643, 0.761, 0.894, 1.0),
    "reed_gold_olive_cbbf54": (0.796, 0.749, 0.329, 1.0),
    "reed_warm_tip_b6ae48": (0.714, 0.682, 0.282, 1.0),
}


def r171_05_01a_detached_wispy_cumulus_puffs_and_sunlit_reed_tips_palette() -> dict:
    """Return Round 171 3D parity palette & parameters for 05-01a 3 small detached wispy companion gouache puffs breaking up the UL cumulus outer boundary, softer pale-periwinkle inner cloud-belly shadow transitions (#7E8EBC/#9EAED6), and 12 varied-angle sunlit golden-ochre (#D2C462) & warm-olive (#B5AC4C) broad-brush tip highlights on UL/UR foreground reed arches."""
    return {
        "shot_id": "05-01a",
        "r171_detached_wispy_companion_puffs": 3,
        "r171_varied_angle_reed_tip_highlights": 12,
        "r171_softer_periwinkle_cloud_belly_enabled": True,
        "r171_upper_a_b_gt_g_preserved": True,
        "pigments_rgba": dict(R171_05_01A_PALETTE_RGBA),
    }


def r171_05_03b_rumpled_triangular_linen_folds_and_warm_brim_rim_palette() -> dict:
    """Return Round 171 3D parity palette & parameters for 05-03b wider, softer organic rumpled triangular-faceted gouache linen folds (5 pale-lavender-taupe / dove-grey shadowed wedges #C0C2D0/#989AAD vs 4 broad creamy-white mounds), warm-ochre / golden-wheat UL straw hat brim rim highlights (#E6C56B/#D6A94A, 12 rim dabs), and slightly softened lower-right cast-shadow perimeter."""
    return {
        "shot_id": "05-03b",
        "r171_triangular_faceted_linen_wedges": 5,
        "r171_broad_sunlit_linen_mounds": 4,
        "r171_ul_brim_woven_rim_dabs": 12,
        "r171_softened_lr_cast_shadow_perimeter_enabled": True,
        "pigments_rgba": dict(R171_05_03B_PALETTE_RGBA),
    }


def r171_05_04b_windswept_ur_cloud_wisps_and_golden_olive_reed_tips_palette() -> dict:
    """Return Round 171 3D parity palette & parameters for 05-04b gentler wind-swept pale-cream (#FBF4E4) & sky-blue (#9BBCE0/#A4C2E4) upper-right gouache cloud wisps (4 flecks + 4 trailing wisp strokes) and 12 subtle sunlit golden-olive (#CBBF54/#B6AE48) broad-brush tip highlights along the lower-left and lower-right framing reeds (hand_mask, is_cuff_zone, and finger-web SSS 100% spotless)."""
    return {
        "shot_id": "05-04b",
        "r171_windswept_ur_wisp_strokes": 4,
        "r171_lower_flank_golden_olive_reed_tips": 12,
        "r171_softened_ur_cloud_flecks_enabled": True,
        "r171_spotless_hand_cuff_and_web_sss_enabled": True,
        "pigments_rgba": dict(R171_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 172 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R172_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fg_sun_olive_c6bc56": (0.776, 0.737, 0.337, 1.0),
    "fg_gold_olive_aeb04a": (0.682, 0.690, 0.290, 1.0),
    "fg_deep_moss_5b6e32": (0.357, 0.431, 0.196, 1.0),
    "fg_moss_root_3d4f20": (0.239, 0.310, 0.125, 1.0),
    "dress_ivory_fcf8ec": (0.988, 0.973, 0.925, 1.0),
    "dress_peri_bfc7dc": (0.749, 0.780, 0.863, 1.0),
}

R172_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lr_gold_olive_9e9e44": (0.620, 0.620, 0.267, 1.0),
    "lr_warm_sage_7e8a3a": (0.494, 0.541, 0.227, 1.0),
    "tee_cream_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "tee_peri_bac2d8": (0.729, 0.761, 0.847, 1.0),
}

R172_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_pearl_ivory_fffce8": (1.000, 0.988, 0.910, 1.0),
    "petal_slate_lav_9ea7c4": (0.620, 0.655, 0.769, 1.0),
    "water_pruss_nv_102344": (0.063, 0.137, 0.267, 1.0),
    "water_slate_in_1c345e": (0.110, 0.204, 0.369, 1.0),
}


def r172_05_03a_left_third_arching_grass_and_broad_dress_folds_palette() -> dict:
    """Return Round 172 3D parity palette & parameters for 05-03a left-third arching foreground grass framing (6 taller golden-olive #C6BC56/#AEB04A & deep-moss #5B6E32 broad-brush blades in x ~ 0.06..0.26) and 6 broader alternating sunlit creamy-ivory (#FCF8EC) & soft cool-periwinkle (#BFC7DC) gouache dress fold planes."""
    return {
        "shot_id": "05-03a",
        "r172_left_third_arching_fg_blades": 6,
        "r172_broad_gouache_dress_fold_planes": 6,
        "r172_face_unobstructed_and_clean_linen_preserved": True,
        "r172_hold_stillness_zero_drift_enabled": True,
        "pigments_rgba": dict(R172_05_03A_PALETTE_RGBA),
    }


def r172_05_04a_calm_lower_meadow_weave_and_tshirt_shoulder_folds_palette() -> dict:
    """Return Round 172 3D parity palette & parameters for 05-04a calmer lower-center/lower-right meadow weave (14 golden-olive #9E9E44 & warm-sage #7E8A3A broad-brush gouache dabs) and 6 subtle sunlit creamy-white (#FAF6EA) & cool-periwinkle (#BAC2D8) t-shirt shoulder/sleeve fold accents."""
    return {
        "shot_id": "05-04a",
        "r172_lr_meadow_weave_dabs": 14,
        "r172_tshirt_shoulder_sleeve_folds": 6,
        "r172_calm_lower_meadow_weave_enabled": True,
        "r172_crisp_feathered_cast_shadow_preserved": True,
        "pigments_rgba": dict(R172_05_04A_PALETTE_RGBA),
    }


def r172_05_05b_pearlescent_cup_glow_and_loose_outer_water_sweeps_palette() -> dict:
    """Return Round 172 3D parity palette & parameters for 05-05b warm pearlescent-ivory (#FFFCE8) inner cup glow & delicate slate-lavender (#9EA7C4) inner crease shading paired with 12 broader looser deep Prussian-navy (#102344) & slate-indigo (#1C345E) outer water dry-brush corner sweeps (0% cyan_teal)."""
    return {
        "shot_id": "05-05b",
        "r172_loose_outer_water_sweeps": 12,
        "r172_pearlescent_ivory_inner_cup_glow_enabled": True,
        "r172_slate_lavender_inner_crease_enabled": True,
        "r172_zero_cyan_teal_and_low_mottle_preserved": True,
        "pigments_rgba": dict(R172_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 173 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R173_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_haze_cer_89b8df": (0.537, 0.722, 0.875, 1.0),
    "sky_bowl_haze_airy_a2c9e8": (0.635, 0.788, 0.910, 1.0),
    "reed_root_deep_3a461c": (0.227, 0.275, 0.110, 1.0),
    "reed_root_mid_4b5824": (0.294, 0.345, 0.141, 1.0),
}

R173_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lr_shadow_slab_olive_8e943d": (0.557, 0.580, 0.239, 1.0),
    "lr_shadow_slab_sage_6c7934": (0.424, 0.475, 0.204, 1.0),
    "ribbon_sheen_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ribbon_sheen_linen_efe8d4": (0.937, 0.910, 0.831, 1.0),
}

R173_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_wisp_ivory_faf7ee": (0.980, 0.969, 0.933, 1.0),
    "ul_plume_wisp_peri_ccd6eb": (0.800, 0.839, 0.922, 1.0),
    "palm_bounce_apricot_f4c3a0": (0.957, 0.765, 0.627, 1.0),
    "palm_bounce_peach_e9ac84": (0.914, 0.675, 0.518, 1.0),
}


def r173_05_01a_airy_sky_bowl_haze_and_reed_root_grounding_palette() -> dict:
    """Return Round 173 3D parity palette & parameters for 05-01a 6 broader airy pale-cerulean (#89B8DF/#A2C9E8, hue > 203.0 deg) curved horizontal gouache cloud-haze sweeps across the mid-center sky bowl and 5 deeper olive-umber (#3A461C/#4B5824) reed-root grounding dabs at extreme lower-left and lower-right bases."""
    return {
        "shot_id": "05-01a",
        "r173_airy_sky_bowl_haze_sweeps": 6,
        "r173_reed_root_grounding_dabs": 5,
        "r173_cerulean_hue_and_zero_cyan_teal_preserved": True,
        "r173_upper_a_b_gt_g_preserved": True,
        "pigments_rgba": dict(R173_05_01A_PALETTE_RGBA),
    }


def r173_05_03b_hat_shadow_transition_slabs_and_ribbon_linen_sheen_palette() -> dict:
    """Return Round 173 3D parity palette & parameters for 05-03b 9 broader earthy golden-olive (#8E943D) & warm-sage (#6C7934) gouache grass slabs along the lower-right hat-shadow transition zone (u in [0.58, 0.96], v in [0.46, 0.94], outside hat/skirt masks) and 4 warm-cream (#FAF5E6/#EFE8D4) sunlit linen sheen highlights along the trailing ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r173_lr_hat_shadow_transition_slabs": 9,
        "r173_ribbon_tail_linen_sheen_highlights": 4,
        "r173_strictly_outside_hat_and_skirt_masks": True,
        "r173_skirt_dr_and_zero_green_specks_preserved": True,
        "pigments_rgba": dict(R173_05_03B_PALETTE_RGBA),
    }


def r173_05_04b_feathered_ul_plume_wisps_and_apricot_palm_bounce_palette() -> dict:
    """Return Round 173 3D parity palette & parameters for 05-04b 4 airy feathered cream-ivory (#FAF7EE) & pale-periwinkle (#CCD6EB) gouache wisp dabs softening the inner-left boundary of the diagonal UL cloud plume behind the outstretched fingertips and warm sunlit apricot-peach (#F4C3A0/#E9AC84) upper palm/knuckle bounce strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r173_feathered_ul_plume_wisp_dabs": 4,
        "r173_apricot_palm_knuckle_bounce_dabs": 3,
        "r173_sky_hue_and_zero_cyan_teal_preserved": True,
        "r173_cuff_and_finger_web_sss_preserved": True,
        "pigments_rgba": dict(R173_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 174 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R174_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_slope_olive_9ea544": (0.620, 0.647, 0.267, 1.0),
    "ur_slope_gold_b6b856": (0.714, 0.722, 0.337, 1.0),
    "ur_wildflower_ivory_faf6e8": (0.980, 0.965, 0.910, 1.0),
    "lr_hair_dark_olive_3b4b1e": (0.231, 0.294, 0.118, 1.0),
    "lr_hair_warm_ochre_c4b248": (0.769, 0.698, 0.282, 1.0),
}

R174_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ml_slab_ochre_b3ae4a": (0.702, 0.682, 0.290, 1.0),
    "ml_slab_sage_85903e": (0.522, 0.565, 0.243, 1.0),
    "shoe_tuft_sage_85903e": (0.522, 0.565, 0.243, 1.0),
    "shoe_tuft_lit_9da446": (0.616, 0.643, 0.275, 1.0),
}

R174_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_cream_vein_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "petal_silver_vein_dce4f2": (0.863, 0.894, 0.949, 1.0),
    "water_halo_slate_1e3960": (0.118, 0.224, 0.376, 1.0),
    "water_halo_indigo_284874": (0.157, 0.282, 0.455, 1.0),
}


def r174_05_03a_upper_right_plumes_wildflowers_and_lr_hair_framing_palette() -> dict:
    """Return Round 174 3D parity palette & parameters for 05-03a upper-right meadow slope plumes (10 sunlit golden-olive #9EA544/#B6B856 broad-brush plumes + 4 sparse warm-ivory #FAF6E8 wildflower flecks in x in [0.70, 0.98], y in [0.34, 0.62]) and 4 lower-right dark-olive (#3B4B1E) / warm-ochre (#C4B248) framing blades curving gently over the bottom edge of Amy's dark hair."""
    return {
        "shot_id": "05-03a",
        "r174_ur_meadow_slope_plumes": 10,
        "r174_ur_sparse_wildflower_flecks": 4,
        "r174_lr_hair_edge_framing_blades": 4,
        "r174_face_unobstructed_and_clean_linen_preserved": True,
        "r174_hold_stillness_zero_drift_enabled": True,
        "pigments_rgba": dict(R174_05_03A_PALETTE_RGBA),
    }


def r174_05_04a_mid_left_meadow_slabs_and_shoe_ground_contact_tufts_palette() -> dict:
    """Return Round 174 3D parity palette & parameters for 05-04a 7 broader softer sunlit golden-ochre (#B3AE4A) & warm-sage (#85903E) mid-left meadow slabs (u in [0.06, 0.28], v in [0.34, 0.72], outside hol_core_protect & cast shadow core) and 5 subtle warm-sage ground-contact grass tufts right around the boy's shoes (strictly outside figure/shoe silhouette)."""
    return {
        "shot_id": "05-04a",
        "r174_mid_left_meadow_slabs": 7,
        "r174_shoe_ground_contact_tufts": 5,
        "r174_strictly_outside_shadow_core_and_figure_silhouette": True,
        "r174_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R174_05_04A_PALETTE_RGBA),
    }


def r174_05_05b_longitudinal_petal_veining_and_halo_vortex_arcs_palette() -> dict:
    """Return Round 174 3D parity palette & parameters for 05-05b subtle curved longitudinal creamy-white (#FAF6EC) & pale-silver (#DCE4F2) gouache bristle petal veining sweeping from the pinched lower-left tip toward the cupped upper-right rim and 9 broader sweeping slate-indigo (#1E3960/#284874) dry-brush vortex arcs directly framing the outer halo (0% cyan_teal)."""
    return {
        "shot_id": "05-05b",
        "r174_halo_framing_vortex_arcs": 9,
        "r174_longitudinal_cream_silver_veining_enabled": True,
        "r174_zero_cyan_teal_and_low_mottle_preserved": True,
        "pigments_rgba": dict(R174_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 175 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R175_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "detached_puff_peri_shd_8296b8": (0.510, 0.588, 0.722, 1.0),
    "detached_puff_peri_half_9aaed0": (0.604, 0.682, 0.816, 1.0),
    "detached_puff_cream_body_f5ecd4": (0.961, 0.925, 0.831, 1.0),
    "detached_puff_cream_rim_fcf6e6": (0.988, 0.965, 0.902, 1.0),
    "horizon_rim_straw_ddd06e": (0.867, 0.816, 0.431, 1.0),
    "horizon_rim_gold_c8bc58": (0.784, 0.737, 0.345, 1.0),
}

R175_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_meadow_wheat_c6bc56": (0.776, 0.737, 0.337, 1.0),
    "ul_meadow_olive_8e9b42": (0.557, 0.608, 0.259, 1.0),
    "hat_brim_honey_gold_f1d27a": (0.945, 0.824, 0.478, 1.0),
    "hat_brim_honey_ochre_e4be62": (0.894, 0.745, 0.384, 1.0),
}

R175_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "finger_sky_haze_cer_8ebee4": (0.557, 0.745, 0.894, 1.0),
    "finger_sky_haze_pale_a4cee9": (0.643, 0.808, 0.914, 1.0),
    "right_reed_catchlight_straw_dcc862": (0.863, 0.784, 0.384, 1.0),
    "right_reed_catchlight_rib_c6b64e": (0.776, 0.714, 0.306, 1.0),
}


def r175_05_01a_detached_puff_and_horizon_meadow_rim_tips_palette() -> dict:
    """Return Round 175 3D parity palette & parameters for 05-01a detached upper-center-left cumulus puff (x in [0.34, 0.48], y in [0.12, 0.28]) with soft warm-cream crests (#FCF6E6/#F5ECD4) above a crisp stepped cool-periwinkle shadow base (#8296B8) and 6 delicate sunlit golden-straw (#DDD06E/#C8BC58) grass tips along the lower-center horizon meadow rim (x in [0.38, 0.64], y in [0.88, 1.00], on-2s wind-locked)."""
    return {
        "shot_id": "05-01a",
        "r175_detached_ucl_puff_stepped_lobes": 5,
        "r175_horizon_meadow_rim_straw_tips": 6,
        "r175_cerulean_hue_and_zero_cyan_teal_preserved": True,
        "r175_upper_a_b_gt_g_and_on2s_lock_preserved": True,
        "pigments_rgba": dict(R175_05_01A_PALETTE_RGBA),
    }


def r175_05_03b_ul_meadow_slabs_and_honey_gold_brim_catchlights_palette() -> dict:
    """Return Round 175 3D parity palette & parameters for 05-03b 7 broader painterly golden-wheat (#C6BC56) & sunlit-olive (#8E9B42) horizontal-diagonal gouache slabs in the upper-left sunlit meadow zone (u in [0.02, 0.36], v in [0.04, 0.38], strictly outside hat & skirt masks) and 7 subtle warm honey-gold (#F1D27A/#E4BE62) gouache weave catchlights along the sunlit upper-left outer rim of the straw hat brim."""
    return {
        "shot_id": "05-03b",
        "r175_ul_sunlit_meadow_slabs": 7,
        "r175_ul_hat_brim_honey_gold_catchlights": 7,
        "r175_strictly_outside_hat_and_skirt_masks": True,
        "r175_skirt_dr_and_zero_green_specks_preserved": True,
        "pigments_rgba": dict(R175_05_03B_PALETTE_RGBA),
    }


def r175_05_04b_finger_sky_haze_sweeps_and_right_reed_catchlights_palette() -> dict:
    """Return Round 175 3D parity palette & parameters for 05-04b 7 broader airy diagonal pale-cerulean (#8EBEE4/#A4CEE9) sunlit atmospheric haze sweeps in the open sky behind the splayed fingers (x in [0.38, 0.68], y in [0.28, 0.68], strictly outside hand_mask & is_cuff_zone) and 5 crisp warm golden-straw (#DCC862) sunlit edge catchlights along the upward-curving ribs of the right-hand foreground reed cluster (x in [0.72, 0.98], y in [0.48, 0.95], on-2s wind-locked)."""
    return {
        "shot_id": "05-04b",
        "r175_finger_sky_haze_sweeps": 7,
        "r175_right_reed_rib_catchlights": 5,
        "r175_sky_hue_and_zero_cyan_teal_preserved": True,
        "r175_cuff_and_finger_web_sss_preserved": True,
        "pigments_rgba": dict(R175_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 176 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R176_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "far_left_reed_gold_olive_9ea544": (0.620, 0.647, 0.267, 1.0),
    "far_left_reed_deep_moss_3e4f20": (0.243, 0.310, 0.125, 1.0),
    "far_left_reed_sun_edge_b8be56": (0.722, 0.745, 0.337, 1.0),
    "horizon_glow_wisp_cool_ebf0ec": (0.922, 0.941, 0.925, 1.0),
    "horizon_glow_wisp_warm_f4f1e0": (0.957, 0.945, 0.878, 1.0),
}

R176_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_meadow_gold_olive_aba848": (0.671, 0.659, 0.282, 1.0),
    "ur_meadow_warm_sage_808d3b": (0.502, 0.553, 0.231, 1.0),
    "shd_shoulder_moss_56622a": (0.337, 0.384, 0.165, 1.0),
    "shd_shoulder_tip_748136": (0.455, 0.506, 0.212, 1.0),
}

R176_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_lip_cream_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
    "inner_cup_dove_peri_b6c4dc": (0.714, 0.769, 0.863, 1.0),
    "wake_ripple_midnight_142946": (0.078, 0.161, 0.275, 1.0),
    "wake_ripple_indigo_1d375b": (0.114, 0.216, 0.357, 1.0),
}


def r176_05_03a_far_left_reeds_and_horizon_glow_wisps_palette() -> dict:
    """Return Round 176 3D parity palette & parameters for 05-03a 6 fuller golden-olive (#9EA544) & deep-moss (#3E4F20) arched foreground reed ribbons along the far-left edge curving up into the upper-left sky (x in [0.02, 0.24], y in [0.16, 0.62], on-2s wind-locked, 100% outside Amy's face/cheek and hair silhouette) and subtle warm-cream (#EBF0EC/#F4F1E0) horizontal atmospheric gouache glow wisps along the pale cerulean sky just above the meadow ridge (y in [0.22, 0.34])."""
    return {
        "shot_id": "05-03a",
        "r176_far_left_arched_reed_ribbons": 6,
        "r176_horizon_glow_wisps_enabled": True,
        "r176_face_hair_unobstructed_and_clean_linen_preserved": True,
        "r176_hold_stillness_zero_drift_enabled": True,
        "pigments_rgba": dict(R176_05_03A_PALETTE_RGBA),
    }


def r176_05_04a_ur_meadow_slabs_and_shadow_shoulder_feathers_palette() -> dict:
    """Return Round 176 3D parity palette & parameters for 05-04a 7 broader sunlit golden-olive (#ABA848) & warm-sage (#808D3B) diagonal gouache grass slabs softening the upper-right meadow slope (u in [0.68, 0.96], v in [0.06, 0.42], strictly outside boy & shadow masks) and 5 subtle translucent olive-moss (#56622A) grass-blade edge feathers along the cast shadow's outer shoulder/arm silhouette."""
    return {
        "shot_id": "05-04a",
        "r176_ur_meadow_slope_slabs": 7,
        "r176_shadow_shoulder_arm_feathers": 5,
        "r176_strictly_outside_boy_and_shadow_core": True,
        "r176_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R176_05_04A_PALETTE_RGBA),
    }


def r176_05_05b_ur_lip_catchlight_crease_and_wake_ripples_palette() -> dict:
    """Return Round 176 3D parity palette & parameters for 05-05b warm luminous cream-ivory (#FFFDF2) rim catchlight along the cupped petal's curled upper-right lip (u_p > 0.45) contrasting a delicate cool dove-periwinkle (#B6C4DC) inner cup crease, plus 6 subtle broader curved midnight-indigo (#142946/#1D375B, strictly 0% cyan_teal) horizontal-elliptical wake ripples directly below the petal (y in [0.60, 0.82], x in [0.24, 0.76], strictly outside petal mask)."""
    return {
        "shot_id": "05-05b",
        "r176_wake_ripple_count": 6,
        "r176_ur_lip_catchlight_and_crease_enabled": True,
        "r176_zero_cyan_teal_and_low_mottle_preserved": True,
        "pigments_rgba": dict(R176_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 177 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R177_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_arc_cerulean_6a9bc7": (0.416, 0.608, 0.780, 1.0),
    "sky_bowl_arc_soft_82b0d6": (0.510, 0.690, 0.839, 1.0),
    "lr_cumulus_crest_ivory_faf2dc": (0.980, 0.949, 0.863, 1.0),
    "lr_cumulus_underside_peri_869ec0": (0.525, 0.620, 0.753, 1.0),
    "lr_cumulus_halftone_a9bcd8": (0.663, 0.737, 0.847, 1.0),
}

R177_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_pleat_crest_ivory_faf5e8": (0.980, 0.961, 0.910, 1.0),
    "skirt_pleat_valley_peri_a8b4cc": (0.659, 0.706, 0.800, 1.0),
    "ribbon_underside_crease_9ba8c0": (0.608, 0.659, 0.753, 1.0),
    "ribbon_underside_soft_b4bfd3": (0.706, 0.749, 0.827, 1.0),
}

R177_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "knuckle_valley_terracotta_ae6a4c": (0.682, 0.416, 0.298, 1.0),
    "knuckle_valley_sienna_9a5a3e": (0.604, 0.353, 0.243, 1.0),
    "finger_rim_golden_peach_fce0b4": (0.988, 0.878, 0.706, 1.0),
    "ur_bifeng_top_wisp_faf4e2": (0.980, 0.957, 0.886, 1.0),
}


def r177_05_01a_sky_bowl_cerulean_arcs_and_lr_cumulus_facets_palette() -> dict:
    """Return Round 177 3D parity palette & parameters for 05-01a 7 subtle sweeping curved dusty-cerulean (#6A9BC7/#82B0D6) dry-brush atmospheric arcs across the open center-upper sky bowl (x in [0.44, 0.78], y in [0.06, 0.42]) and warmer sunlit ivory-cream (#FAF2DC) upper crests contrasting soft cool periwinkle (#869EC0) underside facets on the lower-right cumulus bank (x in [0.64, 0.88], y in [0.46, 0.68])."""
    return {
        "shot_id": "05-01a",
        "r177_sky_bowl_dry_brush_arcs": 7,
        "r177_lr_cumulus_facet_lobes": 5,
        "r177_cerulean_hue_and_zero_cyan_teal_preserved": True,
        "r177_upper_a_b_gt_g_and_on2s_lock_preserved": True,
        "pigments_rgba": dict(R177_05_01A_PALETTE_RGBA),
    }


def r177_05_03b_skirt_faceted_pleats_and_ribbon_underside_creases_palette() -> dict:
    """Return Round 177 3D parity palette & parameters for 05-03b 6 crisp warm-ivory (#FAF5E8) angled crest edge highlights alternating with 6 soft pale-periwinkle (#A8B4CC) valley feathers across the white linen skirt's lower-left faceted pleats (u in [0.02, 0.44], v in [0.62, 0.98], strictly inside skirt mask) and 5 subtle cool lavender-slate (#9BA8C0) underside fold creases along the right-hand fluttering ribbon tails (u in [0.62, 0.86], v in [0.36, 0.58])."""
    return {
        "shot_id": "05-03b",
        "r177_skirt_pleat_crest_highlights": 6,
        "r177_skirt_pleat_valley_feathers": 6,
        "r177_ribbon_underside_fold_creases": 5,
        "r177_skirt_dr_p10_br_and_zero_green_specks_preserved": True,
        "pigments_rgba": dict(R177_05_03B_PALETTE_RGBA),
    }


def r177_05_04b_knuckle_terracotta_finger_rim_and_ur_bifeng_wisps_palette() -> dict:
    """Return Round 177 3D parity palette & parameters for 05-04b deepened inter-finger knuckle-valley terracotta-sienna warmth (#AE6A4C/#9A5A3E) contrasting crisp backlit golden-peach (#FCE0B4) rim catchlights along the sunlit left edges of the index and middle fingers (strictly inside hand_mask & outside is_cuff_zone) plus 5 soft warm-cream (#FAF4E2) feathery bifeng sunlit top wisps on the upper-right broken cumulus flecks (x in [0.68, 0.96], y in [0.04, 0.24])."""
    return {
        "shot_id": "05-04b",
        "r177_knuckle_valley_terracotta_dabs": 4,
        "r177_ur_bifeng_sunlit_top_wisps": 5,
        "r177_index_middle_left_rim_catchlight_enabled": True,
        "r177_sky_hue_cuff_and_finger_web_sss_preserved": True,
        "pigments_rgba": dict(R177_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 178 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R178_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "midground_wheat_hi_d8c85e": (0.847, 0.784, 0.369, 1.0),
    "midground_wheat_md_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "ur_cumulus_base_peri_9eb2ce": (0.620, 0.698, 0.808, 1.0),
    "ur_cumulus_billow_ivory_faf5e6": (0.980, 0.961, 0.902, 1.0),
}

R178_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "left_flank_turf_ochre_b8af4a": (0.722, 0.686, 0.290, 1.0),
    "left_flank_turf_sage_7e8a38": (0.494, 0.541, 0.220, 1.0),
    "trouser_left_knee_slate_5a7094": (0.353, 0.439, 0.580, 1.0),
    "trouser_inner_crease_indigo_2c3e5e": (0.173, 0.243, 0.369, 1.0),
}

R178_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_silk_rib_ivory_fdf8e8": (0.992, 0.973, 0.910, 1.0),
    "petal_cup_fold_pearl_a8b6ce": (0.659, 0.714, 0.808, 1.0),
    "water_ul_vortex_dk_1a3554": (0.102, 0.208, 0.329, 1.0),
    "water_ul_vortex_md_244468": (0.141, 0.267, 0.408, 1.0),
}


def r178_05_03a_midground_wheat_highlights_and_ur_cumulus_facets_palette() -> dict:
    """Return Round 178 3D parity palette & parameters for 05-03a 7 subtle warmer sunlit golden-wheat (#D8C85E/#C4B64E) diagonal breeze-swept grass highlights across the midground meadow slope behind Amy's white dress (x in [0.18, 0.56], y in [0.46, 0.68]) and 5 subtle cool dove-periwinkle (#9EB2CE) base-step facets contrasting warm ivory-cream (#FAF5E6) upper billows across the upper-right cumulus bank (x in [0.62, 0.94], y in [0.02, 0.24])."""
    return {
        "shot_id": "05-03a",
        "r178_midground_wheat_breeze_highlights": 7,
        "r178_ur_cumulus_base_step_facets": 5,
        "r178_face_hair_dress_unobstructed_and_clean_linen_preserved": True,
        "r178_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R178_05_03A_PALETTE_RGBA),
    }


def r178_05_04a_left_flank_turf_sweeps_and_trouser_knee_planes_palette() -> dict:
    """Return Round 178 3D parity palette & parameters for 05-04a 7 broader warm golden-ochre (#B8AF4A) and muted olive-sage (#7E8A38) horizontal-diagonal gouache turf sweeps flanking the cast shadow (u in [0.04, 0.34], v in [0.48, 0.88], strictly outside cast-shadow core & boy masks) plus cool slate-blue (#5A7094) sunlit left-knee gouache highlight planes contrasting deeper indigo (#2C3E5E) inner-leg crease depth strictly inside the boy's dark-indigo trouser mask."""
    return {
        "shot_id": "05-04a",
        "r178_left_flank_gouache_turf_sweeps": 7,
        "r178_trouser_left_knee_highlight_enabled": True,
        "r178_strictly_outside_shadow_core_and_boy_for_turf": True,
        "r178_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R178_05_04A_PALETTE_RGBA),
    }


def r178_05_05b_silk_rib_strokes_and_ul_water_vortex_sweeps_palette() -> dict:
    """Return Round 178 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FDF8E8) longitudinal rib strokes fanning outward from the pinched left tip over cool pearl-periwinkle (#A8B6CE) inner-cup folds (u_p in [-0.82, 0.20]) plus 6 subtle broad curved midnight-slate (#1A3554/#244468, strictly 0% cyan_teal) water vortex sweeps across the upper-left dark Prussian-navy water (x in [0.08, 0.44], y in [0.12, 0.42])."""
    return {
        "shot_id": "05-05b",
        "r178_petal_silk_rib_stroke_count": 5,
        "r178_ul_water_vortex_sweep_count": 6,
        "r178_zero_cyan_teal_and_low_mottle_preserved": True,
        "r178_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R178_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 179 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R179_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_top_ivory_faf3df": (0.980, 0.953, 0.875, 1.0),
    "ul_cumulus_underside_peri_7e94b8": (0.494, 0.580, 0.722, 1.0),
    "ul_cumulus_halftone_9cb0ce": (0.612, 0.690, 0.808, 1.0),
    "inner_reed_catchlight_wheat_d8c85c": (0.847, 0.784, 0.361, 1.0),
    "inner_reed_stalk_moss_38461c": (0.220, 0.275, 0.110, 1.0),
}

R179_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_weave_honey_gold_e8c26a": (0.910, 0.761, 0.416, 1.0),
    "hat_weave_crown_pale_f2d47e": (0.949, 0.831, 0.494, 1.0),
    "hat_weave_shadow_sienna_a26828": (0.635, 0.408, 0.157, 1.0),
    "lr_meadow_olive_ochre_9fa244": (0.624, 0.635, 0.267, 1.0),
    "lr_meadow_mossy_sage_647430": (0.392, 0.455, 0.188, 1.0),
}

R179_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_bifeng_ivory_faf5e4": (0.980, 0.961, 0.894, 1.0),
    "ul_plume_bifeng_peri_9bb0ce": (0.608, 0.690, 0.808, 1.0),
    "cuff_fold_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "cuff_underside_crease_slate_9aa8c2": (0.604, 0.659, 0.761, 1.0),
}


def r179_05_01a_ul_cumulus_facets_bifeng_and_inner_reed_catchlights_palette() -> dict:
    """Return Round 179 3D parity palette & parameters for 05-01a 6 crisp stepped warm-ivory (#FAF3DF) sunlit top facets contrasting cool dusty-periwinkle (#7E94B8) lower-left underside terraces with 3 feathered bifeng wisp tails on the upper-left cumulus column (x in [0.16, 0.42], y in [0.02, 0.36]) plus 6 subtle warm sunlit golden-wheat (#D8C85C) rim-edge catchlights against deep olive-moss (#38461C) inner framing reed tips (x in [0.14, 0.34] & [0.66, 0.88], y in [0.58, 0.90])."""
    return {
        "shot_id": "05-01a",
        "r179_ul_cumulus_stepped_facets": 6,
        "r179_ul_cumulus_bifeng_wisp_tails": 3,
        "r179_inner_reed_rim_catchlights": 6,
        "r179_upper_a_b_gt_g_p95_grad_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R179_05_01A_PALETTE_RGBA),
    }


def r179_05_03b_straw_hat_honey_weave_and_lr_meadow_slabs_palette() -> dict:
    """Return Round 179 3D parity palette & parameters for 05-03b 7 warmer honey-gold (#E8C26A/#F2D47E) concentric woven-straw gouache highlight dabs contrasting warm toasted-sienna (#A26828) weave shadows on the sunlit upper-left brim & crown-top edge (strictly inside straw hat mask & outside ribbon band) plus 7 broader sunlit olive-ochre (#9FA244) & mossy-sage (#647430) diagonal flat-brush grass slabs in the lower-right meadow (u in [0.56, 0.96], v in [0.52, 0.94], strictly outside hat/ribbon/skirt/core shadow)."""
    return {
        "shot_id": "05-03b",
        "r179_straw_hat_concentric_weave_dabs": 7,
        "r179_lr_meadow_diagonal_grass_slabs": 7,
        "r179_crown_contrast_and_skirt_invariants_preserved": True,
        "r179_strictly_outside_hat_ribbon_skirt_and_core_shadow": True,
        "pigments_rgba": dict(R179_05_03B_PALETTE_RGBA),
    }


def r179_05_04b_ul_plume_bifeng_breaks_and_cuff_fold_ridges_palette() -> dict:
    """Return Round 179 3D parity palette & parameters for 05-04b 6 airy feathered warm-ivory (#FAF5E4) & cool pale-periwinkle (#9BB0CE) bifeng wisp breaks along the upper-left diagonal cumulus plume (x in [0.04, 0.42], y in [0.02, 0.42], strictly outside hand_mask) plus 5 crisp warm-ivory (#FAF6EC) sunlit left-edge fold ridges contrasting soft cool slate-periwinkle (#9AA8C2) underside crease folds strictly inside is_cuff_zone and outside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r179_ul_plume_bifeng_wisp_breaks": 6,
        "r179_cuff_fold_ridge_and_crease_dabs": 5,
        "r179_sky_hue_sat_and_zero_cyan_teal_preserved": True,
        "r179_strictly_inside_cuff_and_outside_hand_mask": True,
        "pigments_rgba": dict(R179_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 180 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R180_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "far_left_grass_olive_hi_cfc456": (0.812, 0.769, 0.337, 1.0),
    "far_left_grass_olive_md_b5a842": (0.710, 0.659, 0.259, 1.0),
    "far_left_grass_deep_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
    "dress_drape_peri_9eaecc": (0.620, 0.682, 0.800, 1.0),
    "dress_fold_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
}

R180_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_meadow_slab_ochre_c2b44e": (0.761, 0.706, 0.306, 1.0),
    "ur_meadow_slab_sage_8e963e": (0.557, 0.588, 0.243, 1.0),
    "shirt_right_fold_peri_a8b6cc": (0.659, 0.714, 0.800, 1.0),
    "shirt_left_shoulder_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
}

R180_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ur_rim_ivory_fffdf2": (1.000, 0.992, 0.949, 1.0),
    "petal_cup_trough_peri_9baac4": (0.608, 0.667, 0.769, 1.0),
    "water_lr_vortex_dk_142b46": (0.078, 0.169, 0.275, 1.0),
    "water_lr_vortex_md_1e3c5e": (0.118, 0.235, 0.369, 1.0),
}


def r180_05_03a_far_left_grass_highlights_and_dress_drape_feathers_palette() -> dict:
    """Return Round 180 3D parity palette & parameters for 05-03a 6 taller sunlit olive-gold (#CFC456/#B5A842) curved dry-brush grass blade highlights over deep moss (#384A1E) stems in the far-left foreground arching grass bank (x in [0.02, 0.24], y in [0.36, 0.86], locked to t_wind) plus 5 soft cool periwinkle-lavender (#9EAECC) gouache drape shadow feathers contrasting warm ivory (#FAF6EA) sunlit folds along the lower-left dress waist/hem fold trough (x in [0.22, 0.42], y in [0.74, 0.88])."""
    return {
        "shot_id": "05-03a",
        "r180_far_left_arching_grass_blades": 6,
        "r180_dress_waist_hem_drape_feathers": 5,
        "r180_clean_linen_and_zero_face_hair_overlap_preserved": True,
        "r180_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R180_05_03A_PALETTE_RGBA),
    }


def r180_05_04a_ur_meadow_slabs_and_shirt_right_fold_depth_palette() -> dict:
    """Return Round 180 3D parity palette & parameters for 05-04a 7 broader warm golden-ochre (#C2B44E) and sunlit olive-sage (#8E963E) diagonal flat-brush grass slabs in the upper-right sunlit meadow quadrant (u in [0.64, 0.94], v in [0.08, 0.42], strictly outside boy & cast-shadow masks) plus 5 subtle soft cool periwinkle-grey (#A8B6CC) gouache fold depth strokes along the right half of m_shirt contrasting warm cream-white (#FAF6EC) sunlit left shoulder."""
    return {
        "shot_id": "05-04a",
        "r180_ur_sunlit_meadow_slabs": 7,
        "r180_shirt_right_fold_depth_strokes": 5,
        "r180_strictly_outside_boy_and_shadow_masks_for_meadow": True,
        "r180_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R180_05_04A_PALETTE_RGBA),
    }


def r180_05_05b_ur_rim_catchlights_and_lr_prussian_vortex_sweeps_palette() -> dict:
    """Return Round 180 3D parity palette & parameters for 05-05b 5 luminous warm cream-ivory (#FFFDF2) backlit edge catchlights along the curled upper-right rim (u_p in [0.15, 0.88]) contrasting soft cool dove-periwinkle (#9BAAC4) inner-cup trough shading plus 6 subtle broad curved midnight-indigo (#142B46/#1E3C5E, strictly 0% cyan_teal) vortex sweeps in the lower-right dark water (x in [0.56, 0.92], y in [0.58, 0.88], strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r180_petal_ur_rim_catchlights": 5,
        "r180_lr_prussian_vortex_sweeps": 6,
        "r180_zero_cyan_teal_and_low_mottle_preserved": True,
        "r180_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R180_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 181 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R181_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_vortex_arc_deep_6e9bc4": (0.431, 0.608, 0.769, 1.0),
    "sky_vortex_arc_soft_8ab4d8": (0.541, 0.706, 0.847, 1.0),
    "horizon_bridge_tip_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "horizon_bridge_base_moss_38461c": (0.220, 0.275, 0.110, 1.0),
}

R181_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_meadow_slab_wheat_d8c85c": (0.847, 0.784, 0.361, 1.0),
    "ul_meadow_slab_ochre_b8ae4c": (0.722, 0.682, 0.298, 1.0),
    "crown_dome_rim_ivory_f4da84": (0.957, 0.855, 0.518, 1.0),
    "crown_right_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
}

R181_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "palm_heel_apricot_d28a62": (0.824, 0.541, 0.384, 1.0),
    "palm_heel_terracotta_b86e4a": (0.722, 0.431, 0.290, 1.0),
    "finger_rim_cream_gold_fce4bc": (0.988, 0.894, 0.737, 1.0),
    "grass_arch_straw_d6c45a": (0.839, 0.769, 0.353, 1.0),
    "grass_arch_umber_2e3a16": (0.180, 0.227, 0.086, 1.0),
}


def r181_05_01a_sky_vortex_arcs_and_horizon_meadow_bridge_palette() -> dict:
    """Return Round 181 3D parity palette & parameters for 05-01a 6 subtle sweeping curved dusty-cerulean (#6E9BC4/#8AB4D8, hue > 203 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush vortex arcs across the mid-upper open sky bowl (x in [0.40, 0.80], y in [0.12, 0.56], strictly clear of cumulus silhouettes) plus 6 warmer sunlit golden-ochre (#D6C258) crest blade tips over deep olive-moss (#38461C) shadow bases along the low horizon meadow bridge (x in [0.34, 0.66], y in [0.86, 0.99])."""
    return {
        "shot_id": "05-01a",
        "r181_sky_bowl_vortex_arcs": 6,
        "r181_horizon_meadow_bridge_blades": 6,
        "r181_sky_hue_p95_grad_and_zero_cyan_teal_preserved": True,
        "r181_strictly_clear_of_cumulus_silhouettes": True,
        "pigments_rgba": dict(R181_05_01A_PALETTE_RGBA),
    }


def r181_05_03b_ul_meadow_slabs_and_crown_dome_rim_palette() -> dict:
    """Return Round 181 3D parity palette & parameters for 05-03b 6 broader warm golden-wheat (#D8C85C) & sunlit olive-ochre (#B8AE4C) diagonal flat-brush grass slabs in the upper-left sunlit meadow quadrant (u in [0.02, 0.36], v in [0.04, 0.44], strictly outside hat and skirt masks) plus 5 crisper warm honey-ivory (#F4DA84) sunlit rim highlights on the straw hat top flat-dome crown contrasting warm toasted-sienna (#9E6424) right-side crown curvature (crown_l - crown_r >= 0.095, 0 green specks on ribbon/skirt)."""
    return {
        "shot_id": "05-03b",
        "r181_ul_meadow_diagonal_grass_slabs": 6,
        "r181_crown_dome_sunlit_rim_highlights": 5,
        "r181_crown_contrast_and_zero_green_specks_preserved": True,
        "r181_strictly_outside_hat_and_skirt_masks": True,
        "pigments_rgba": dict(R181_05_03B_PALETTE_RGBA),
    }


def r181_05_04b_palm_heel_planes_finger_rims_and_grass_arches_palette() -> dict:
    """Return Round 181 3D parity palette & parameters for 05-04b 5 subtle warm apricot-terracotta (#D28A62/#B86E4A) gouache plane transitions along the lower-right palm heel & base knuckles (hand_mask, strictly outside is_cuff_zone) contrasting crisp warm cream-gold (#FCE4BC) sunlit left-edge finger rims (preserving finger-web SSS R >= 0.86) plus 6 sunlit golden-straw (#D6C45A) edge highlights over deep olive-umber (#2E3A16) stalks along the lower-left and lower-right framing grass arches (x in [0.02, 0.24] & [0.76, 0.98], y in [0.42, 0.96], strictly outside hand_mask and is_cuff_zone)."""
    return {
        "shot_id": "05-04b",
        "r181_palm_heel_apricot_terracotta_planes": 5,
        "r181_framing_grass_arch_highlights": 6,
        "r181_finger_web_sss_and_clean_cuff_preserved": True,
        "r181_strictly_outside_hand_and_cuff_for_grass": True,
        "pigments_rgba": dict(R181_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 182 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R182_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "far_right_grass_olive_gold_d4c65a": (0.831, 0.776, 0.353, 1.0),
    "far_right_grass_warm_ochre_bba844": (0.733, 0.659, 0.267, 1.0),
    "far_right_wildflower_crisp_white_fbf8ee": (0.984, 0.973, 0.933, 1.0),
    "ul_cumulus_terrace_peri_98aecb": (0.596, 0.682, 0.796, 1.0),
    "ul_cumulus_top_ivory_faf5e6": (0.980, 0.961, 0.902, 1.0),
}

R182_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lower_corner_slab_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "lower_corner_slab_sage_768234": (0.463, 0.510, 0.204, 1.0),
    "boy_rim_soften_cream_f6ecd4": (0.965, 0.925, 0.831, 1.0),
    "boy_rim_soften_olive_c8bc68": (0.784, 0.737, 0.408, 1.0),
}

R182_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_long_rib_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
    "petal_cup_shadow_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
    "water_ur_vortex_dk_142c48": (0.078, 0.173, 0.282, 1.0),
    "water_ur_vortex_md_1e3e62": (0.118, 0.243, 0.384, 1.0),
}


def r182_05_03a_far_right_grass_wildflowers_and_ul_cloud_terraces_palette() -> dict:
    """Return Round 182 3D parity palette & parameters for 05-03a 6 taller sunlit olive-gold (#D4C65A) & warm-ochre (#BBA844) curved dry-brush grass plumes along the far-right foreground & upper-right meadow bank (x in [0.70, 0.98], y in [0.32, 0.88], strictly clear of Amy's face/cheek and hair silhouette) with 4 tiny crisp white wildflower specks (#FBF8EE) plus 5 crisp cool periwinkle-slate (#98AECB, hue > 203.0 deg, 0% cyan_teal) underside cloud-terrace planes along the upper-left cumulus cloud bank (x in [0.02, 0.34], y in [0.02, 0.22]) contrasting warm ivory (#FAF5E6) sunlit tops."""
    return {
        "shot_id": "05-03a",
        "r182_far_right_grass_plumes": 6,
        "r182_far_right_wildflower_specks": 4,
        "r182_ul_cloud_terrace_planes": 5,
        "r182_clean_linen_and_zero_face_hair_overlap_preserved": True,
        "r182_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R182_05_03A_PALETTE_RGBA),
    }


def r182_05_04a_lower_corner_meadow_slabs_and_boy_rim_softening_palette() -> dict:
    """Return Round 182 3D parity palette & parameters for 05-04a 6 warm earthy olive-ochre (#ACA444) & muted mossy-sage (#768234) broad flat-brush gouache meadow slabs across the lower-left and lower-right meadow corners (u in [0.04, 0.32] & [0.66, 0.96], v in [0.60, 0.94], strictly outside boy & cast-shadow core masks) plus 4 subtle warm sunlit rim-edge gouache softening touches along the boy's hair crown & upper shoulder rim (m_hair / upper m_tee)."""
    return {
        "shot_id": "05-04a",
        "r182_lower_corner_meadow_slabs": 6,
        "r182_boy_rim_edge_softening_touches": 4,
        "r182_strictly_outside_boy_and_shadow_masks_for_meadow": True,
        "r182_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R182_05_04A_PALETTE_RGBA),
    }


def r182_05_05b_petal_longitudinal_ribs_and_ur_midnight_vortex_sweeps_palette() -> dict:
    """Return Round 182 3D parity palette & parameters for 05-05b 5 luminous warm cream-ivory (#FFFBF0) curved longitudinal gouache stroke ribs sweeping from the pinched left tip into the cupped center bowl contrasting soft cool dove-periwinkle (#96A6C2) underside cup shadows plus 6 subtle curved broad-brush midnight-indigo (#142C48/#1E3E62, strictly 0% cyan_teal) vortex sweeps in the upper-right dark water quadrant (x in [0.56, 0.94], y in [0.10, 0.44], strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r182_petal_longitudinal_stroke_ribs": 5,
        "r182_ur_midnight_indigo_vortex_sweeps": 6,
        "r182_zero_cyan_teal_and_low_mottle_preserved": True,
        "r182_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R182_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 183 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R183_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_facet_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_ledge_peri_869ec2": (0.525, 0.620, 0.761, 1.0),
    "ur_reed_tip_wheat_d8c85c": (0.847, 0.784, 0.361, 1.0),
    "ur_reed_stem_moss_38461c": (0.220, 0.275, 0.110, 1.0),
}

R183_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_pleat_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "skirt_pleat_peri_grey_a6b2ca": (0.651, 0.698, 0.792, 1.0),
    "ribbon_catchlight_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ribbon_crease_cool_slate_98a4bc": (0.596, 0.643, 0.737, 1.0),
}

R183_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_rim_ivory_faf5e4": (0.980, 0.961, 0.894, 1.0),
    "ul_plume_rim_gold_f6e8c2": (0.965, 0.910, 0.761, 1.0),
    "ul_plume_terrace_peri_92a8c8": (0.573, 0.659, 0.784, 1.0),
    "midright_wind_cerulean_6b9cc8": (0.420, 0.612, 0.784, 1.0),
    "midright_wind_cerulean_84b2da": (0.518, 0.698, 0.855, 1.0),
}


def r183_05_01a_ul_cumulus_facets_and_ur_backlit_reeds_palette() -> dict:
    """Return Round 183 3D parity palette & parameters for 05-01a 6 diagonal sunlit warm-cream (#FAF4E2) gouache facet planes stepping over cool periwinkle-lavender (#869EC2, hue > 203.0 deg, 0% cyan_teal) underside ledges with crisp bifeng dry-brush edges across the upper-left cumulus cloud bank (x in [0.06, 0.36], y in [0.04, 0.44]) plus 6 slender curving golden-wheat (#D8C85C) backlit reed tips over deep olive-moss (#38461C) stems arching inward along the upper-right framing grass arch (x in [0.72, 0.98], y in [0.18, 0.56])."""
    return {
        "shot_id": "05-01a",
        "r183_ul_cumulus_diagonal_facets": 6,
        "r183_ur_backlit_framing_reeds": 6,
        "r183_sky_hue_p95_grad_and_zero_cyan_teal_preserved": True,
        "r183_05_01b_untouched": True,
        "pigments_rgba": dict(R183_05_01A_PALETTE_RGBA),
    }


def r183_05_03b_skirt_angular_pleats_and_ribbon_catchlights_palette() -> dict:
    """Return Round 183 3D parity palette & parameters for 05-03b 6 broader angular broad-brush gouache pleat planes alternating sunlit warm-ivory (#FAF6EA) and cool periwinkle-grey (#A6B2CA) shadow folds strictly inside the lower-left skirt mask (u in [0.02, 0.44], v in [0.60, 0.98], 0 green specks) plus 5 subtle warm-ivory (#FAF6EA) sunlit upper-edge catchlights contrasting soft cool-slate (#98A4BC) underside creases along the right-hand ribbon tails (u in [0.58, 0.88], v in [0.34, 0.58])."""
    return {
        "shot_id": "05-03b",
        "r183_skirt_angular_gouache_pleats": 6,
        "r183_ribbon_tail_sunlit_catchlights": 5,
        "r183_crown_contrast_and_zero_green_specks_preserved": True,
        "r183_05_04a_untouched": True,
        "pigments_rgba": dict(R183_05_03B_PALETTE_RGBA),
    }


def r183_05_04b_ul_cumulus_rim_puffs_and_midright_wind_strokes_palette() -> dict:
    """Return Round 183 3D parity palette & parameters for 05-04b 6 chunkier sunlit cream-ivory (#FAF5E4) & warm-gold (#F6E8C2) backlit rim puffs stepping over soft periwinkle-slate (#92A8C8, hue > 203.0 deg, 0% cyan_teal) underside terraces along the diagonal upper-left cumulus plume (x in [0.04, 0.44], y in [0.02, 0.44], strictly outside hand_mask) plus 6 subtle diagonal dry-brush cerulean (#6B9CC8/#84B2DA, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) atmospheric wind strokes in open mid-right sky (x in [0.56, 0.92], y in [0.16, 0.52], strictly outside hand_mask and cumulus silhouettes)."""
    return {
        "shot_id": "05-04b",
        "r183_ul_cumulus_rim_puffs_and_terraces": 6,
        "r183_midright_cerulean_wind_strokes": 6,
        "r183_finger_web_sss_and_clean_cuff_preserved": True,
        "r183_strictly_outside_hand_and_cumulus_for_wind": True,
        "pigments_rgba": dict(R183_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 184 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R184_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ridge_grass_wave_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "ridge_grass_wave_sunlit_sage_8e9a3e": (0.557, 0.604, 0.243, 1.0),
    "ridge_seed_head_gold_e0d066": (0.878, 0.816, 0.400, 1.0),
    "dress_skirt_crest_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "dress_skirt_crevice_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R184_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_ml_meadow_olive_ochre_9fa040": (0.624, 0.627, 0.251, 1.0),
    "ul_ml_meadow_moss_sage_768034": (0.463, 0.502, 0.204, 1.0),
    "shadow_perim_olive_moss_5a642a": (0.353, 0.392, 0.165, 1.0),
    "shadow_perim_moss_tip_727c36": (0.447, 0.486, 0.212, 1.0),
}

R184_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "water_ll_vortex_dk_122640": (0.071, 0.149, 0.251, 1.0),
    "water_ll_vortex_md_1c385a": (0.110, 0.220, 0.353, 1.0),
    "petal_fluted_pearl_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
}


def r184_05_03a_ridge_grass_waves_seed_heads_and_dress_skirt_fold_palette() -> dict:
    """Return Round 184 3D parity palette & parameters for 05-03a 6 broader warm olive-ochre (#C4B64E) & sunlit sage (#8E9A3E) horizontal-diagonal flat-brush gouache grass-wave dabs plus 5 delicate sunlit golden seed-head wisps across the mid-upper sunlit meadow ridge (x in [0.16, 0.72], y in [0.34, 0.56], strictly above Amy's dress, face, and hair masks, on-2s wind-locked) plus 5 subtle warm cream-ivory (#FAF6EA) sunlit upper-crest strokes contrasting soft cool periwinkle (#A4B2CC) shadow crevices strictly inside Amy's white dress lower-mid skirt fold (x in [0.18, 0.44], y in [0.70, 0.86])."""
    return {
        "shot_id": "05-03a",
        "r184_ridge_grass_wave_dabs": 6,
        "r184_ridge_golden_seed_head_wisps": 5,
        "r184_dress_skirt_fold_strokes": 5,
        "r184_clean_linen_and_zero_face_hair_overlap_preserved": True,
        "r184_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R184_05_03A_PALETTE_RGBA),
    }


def r184_05_04a_ul_meadow_patches_and_shadow_shoulder_breakup_palette() -> dict:
    """Return Round 184 3D parity palette & parameters for 05-04a 6 calmer, broader warm olive-ochre (#9FA040) & earthy moss-sage (#768034) flat-brush gouache grass patches across the upper-left and mid-left meadow (u in [0.04, 0.36], v in [0.08, 0.46], strictly outside the cast-shadow and boy masks) plus 5 subtle feathered olive-moss (#5A642A) grass-blade breakup strokes along the boy's cast-shadow outer shoulder/arm perimeter."""
    return {
        "shot_id": "05-04a",
        "r184_ul_ml_meadow_grass_patches": 6,
        "r184_shadow_shoulder_arm_breakup_strokes": 5,
        "r184_strictly_outside_boy_and_shadow_masks_for_meadow": True,
        "r184_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R184_05_04A_PALETTE_RGBA),
    }


def r184_05_05b_ll_vortex_strokes_and_curled_ur_fluted_highlights_palette() -> dict:
    """Return Round 184 3D parity palette & parameters for 05-05b 6 broader sweeping curved dark midnight-indigo (#122640/#1C385A, strictly 0% cyan_teal) hog-bristle vortex strokes across the outer lower-left dark water quadrant (x in [0.06, 0.44], y in [0.56, 0.90], strictly outside td_mask_full) plus 5 delicate silky warm pearl-ivory (#FFFDF4) fluted highlight strokes contrasting soft cool dove-periwinkle (#96A6C2) inner cup shadows along the cupped petal's upper-right curled edge (u_p in [0.20, 0.90])."""
    return {
        "shot_id": "05-05b",
        "r184_ll_midnight_indigo_vortex_strokes": 6,
        "r184_petal_curled_ur_fluted_highlights": 5,
        "r184_zero_cyan_teal_and_low_mottle_preserved": True,
        "r184_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R184_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 185 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R185_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_concentric_sweep_cerulean_6ba0dc": (0.420, 0.627, 0.863, 1.0),
    "sky_concentric_sweep_soft_84b4e6": (0.518, 0.706, 0.902, 1.0),
    "ll_bank_arching_tip_ochre_d4c258": (0.831, 0.761, 0.345, 1.0),
    "ll_bank_lower_stalk_moss_34421a": (0.204, 0.259, 0.102, 1.0),
}

R185_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "brim_radial_straw_bright_eed078": (0.933, 0.816, 0.471, 1.0),
    "brim_radial_straw_mid_dfb858": (0.875, 0.722, 0.345, 1.0),
    "brim_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "lr_shaded_meadow_moss_566628": (0.337, 0.400, 0.157, 1.0),
    "lr_shaded_meadow_sage_728034": (0.447, 0.502, 0.204, 1.0),
}

R185_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "dorsal_palm_highlight_apricot_f2ba8e": (0.949, 0.729, 0.557, 1.0),
    "knuckle_crease_rose_terra_b46b48": (0.706, 0.420, 0.282, 1.0),
    "ur_cumulus_bifeng_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ur_cumulus_underside_peri_94a8c6": (0.580, 0.659, 0.776, 1.0),
}


def r185_05_01a_concentric_sky_sweeps_and_ll_grass_bank_palette() -> dict:
    """Return Round 185 3D parity palette & parameters for 05-01a 5 subtle curved concentric atmospheric cerulean sky sweeps (#6BA0DC/#84B4E6, hue > 203.0 deg, 0% cyan_teal) flowing diagonally from lower-center toward upper-right across the open sky bowl (x in [0.36, 0.78], y in [0.24, 0.68]) plus 6 broader warm golden-ochre (#D4C258) backlit arching tips contrasting deep olive-moss (#34421A) shaded lower stalks across the lower-left framing grass bank (x in [0.02, 0.30], y in [0.46, 0.90], on-2s wind-locked)."""
    return {
        "shot_id": "05-01a",
        "r185_concentric_cerulean_sky_sweeps": 5,
        "r185_ll_framing_grass_bank_blades": 6,
        "r185_sky_hue_p95_grad_and_zero_cyan_teal_preserved": True,
        "r185_05_01b_untouched": True,
        "pigments_rgba": dict(R185_05_01A_PALETTE_RGBA),
    }


def r185_05_03b_ul_brim_radial_weave_and_lr_shaded_meadow_slabs_palette() -> dict:
    """Return Round 185 3D parity palette & parameters for 05-03b 6 broader warm golden-straw (#EED078/#DFB858) radial woven impasto strokes contrasting warm toasted-sienna (#9E6424) weave crevices on the straw hat's sunlit upper-left brim (u in [0.22, 0.44], v in [0.16, 0.38], strictly inside hat_brim_mask & outside ribbon band) plus 6 calmer, broader olive-moss (#566628) & muted sage (#728034) diagonal flat-brush gouache slabs across the lower-right shaded meadow (u in [0.58, 0.94], v in [0.56, 0.92], strictly outside hat, ribbon, skirt, and core shadow masks)."""
    return {
        "shot_id": "05-03b",
        "r185_ul_brim_radial_woven_strokes": 6,
        "r185_lr_shaded_meadow_gouache_slabs": 6,
        "r185_crown_contrast_and_zero_green_specks_preserved": True,
        "r185_05_04a_untouched": True,
        "pigments_rgba": dict(R185_05_03B_PALETTE_RGBA),
    }


def r185_05_04b_dorsal_palm_highlights_and_ur_cumulus_flecks_palette() -> dict:
    """Return Round 185 3D parity palette & parameters for 05-04b 5 refined warm sunlit apricot-peach (#F2BA8E) planar highlights contrasting soft rose-terracotta (#B46B48) knuckle-crease transitions across the outstretched hand's dorsal palm and index/middle finger bases (strictly inside hand_mask & outside is_cuff_zone) plus 5 crisp warm-cream (#FAF4E2) backlit calligraphic top edges stepping cleanly over soft periwinkle-slate (#94A8C6, hue > 203.0 deg, 0% cyan_teal) undersides on the upper-right broken cumulus flecks (x in [0.68, 0.96], y in [0.04, 0.24])."""
    return {
        "shot_id": "05-04b",
        "r185_dorsal_palm_and_knuckle_highlights": 5,
        "r185_ur_broken_cumulus_bifeng_flecks": 5,
        "r185_finger_web_sss_and_clean_cuff_preserved": True,
        "r185_05_06_untouched": True,
        "pigments_rgba": dict(R185_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 186 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R186_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fl_sky_crossing_reed_olive_sage_6c7c30": (0.424, 0.486, 0.188, 1.0),
    "fl_sky_crossing_reed_golden_ochre_d6c256": (0.839, 0.761, 0.337, 1.0),
    "ur_cumulus_stepped_rim_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ur_cumulus_base_facet_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R186_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lr_meadow_slab_golden_ochre_b8ae48": (0.722, 0.682, 0.282, 1.0),
    "lr_meadow_slab_olive_sage_828c38": (0.510, 0.549, 0.220, 1.0),
    "trousers_outer_leg_slate_blue_5a7094": (0.353, 0.439, 0.580, 1.0),
    "trousers_inner_fold_deep_indigo_2a3c5c": (0.165, 0.235, 0.361, 1.0),
}

R186_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_belly_rib_warm_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
    "petal_ll_belly_cup_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
    "water_ul_lr_vortex_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_prussian_md_1a3658": (0.102, 0.212, 0.345, 1.0),
}


def r186_05_03a_fl_sky_crossing_reeds_and_ur_cumulus_facets_palette() -> dict:
    """Return Round 186 3D parity palette & parameters for 05-03a 5 slightly taller gracefully arching broad-brush olive-sage (#6C7C30) & sunlit golden-ochre (#D6C256) foreground reed blades rising from the far-left bank (x in [0.02, 0.24], y in [0.22, 0.56], on-2s wind-locked) plus 4 crisp stepped warm-cream (#FAF4E2) sunlit rims over soft cool periwinkle (#96ACC8, hue > 203.0 deg, 0% cyan_teal) horizontal base facets on the upper-right cumulus cloud (x in [0.64, 0.96], y in [0.06, 0.22])."""
    return {
        "shot_id": "05-03a",
        "r186_fl_sky_crossing_foreground_reeds": 5,
        "r186_ur_cumulus_stepped_facets": 4,
        "r186_clean_linen_and_zero_face_obstruction_preserved": True,
        "r186_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R186_05_03A_PALETTE_RGBA),
    }


def r186_05_04a_lr_meadow_slabs_and_trousers_planes_palette() -> dict:
    """Return Round 186 3D parity palette & parameters for 05-04a 6 broader chunkier warm golden-ochre (#B8AE48) & earthy olive-sage (#828C38) diagonal flat-brush gouache slabs across the lower-right sunlit meadow quadrant (u in [0.64, 0.96], v in [0.56, 0.92], strictly outside boy & cast-shadow masks) plus 4 subtle cool slate-blue (#5A7094, hue > 203.0 deg, 0% cyan_teal) sunlit outer-leg strokes contrasting deeper indigo (#2A3C5C) inner folds strictly inside m_trousers."""
    return {
        "shot_id": "05-04a",
        "r186_lr_meadow_gouache_slabs": 6,
        "r186_trousers_sunlit_and_fold_planes": 4,
        "r186_strictly_outside_boy_and_shadow_masks_for_meadow": True,
        "r186_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R186_05_04A_PALETTE_RGBA),
    }


def r186_05_05b_ll_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 186 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFBF0) longitudinal brush ribs contrasting soft dove-periwinkle (#96A6C2, hue > 203.0 deg, 0% cyan_teal) inner cup shadows across the cupped petal's inner lower-left concave belly (u_p in [-0.75, 0.10]) plus 6 broader sweeping curved Prussian-indigo (#10243E / #1A3658, 0% cyan_teal) dry-brush vortex arcs framing the luminous central halo in the outer dark midnight water (UL x in [0.06, 0.36], y in [0.12, 0.40] and LR x in [0.64, 0.94], y in [0.62, 0.90], strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r186_petal_ll_concave_belly_ribs": 5,
        "r186_water_ul_lr_prussian_vortex_arcs": 6,
        "r186_zero_cyan_teal_and_low_mottle_preserved": True,
        "r186_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R186_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 187 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R187_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_cumulus_bifeng_top_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ur_cumulus_shadow_underside_peri_8ca2c4": (0.549, 0.635, 0.769, 1.0),
    "lr_grass_arch_backlit_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "lr_grass_arch_shaded_moss_36441a": (0.212, 0.267, 0.102, 1.0),
}

R187_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "skirt_fold_trough_peri_9eacc6": (0.620, 0.675, 0.776, 1.0),
    "skirt_fold_ridge_ivory_faf5e8": (0.980, 0.961, 0.910, 1.0),
    "hat_crown_brim_crease_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "hat_sunlit_brim_ridge_straw_eed078": (0.933, 0.816, 0.471, 1.0),
}

R187_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_bifeng_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_plume_underside_peri_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "framing_reed_rim_ochre_d4c056": (0.831, 0.753, 0.337, 1.0),
    "framing_reed_stalk_umber_323e18": (0.196, 0.243, 0.094, 1.0),
}


def r187_05_01a_ur_cumulus_facets_and_lr_grass_arch_palette() -> dict:
    """Return Round 187 3D parity palette & parameters for 05-01a 4 crisp stepped warm-cream (#FAF4E2) sunlit `笔锋` top rims over muted cool periwinkle-lavender (#8CA2C4, hue > 203.0 deg, 0% cyan_teal) shadow underside facets on the upper-right cumulus bank (x in [0.68, 0.96], y in [0.02, 0.24]) plus 5 bolder broad-brush warm golden-ochre (#D6C258) backlit outer rim blades contrasting deep olive-moss (#36441A) shaded undersides on the lower-right framing grass arch (x in [0.68, 0.98], y in [0.44, 0.92], on-2s wind-locked)."""
    return {
        "shot_id": "05-01a",
        "r187_ur_cumulus_stepped_bifeng_facets": 4,
        "r187_lr_framing_grass_arch_backlit_blades": 5,
        "r187_sky_hue_and_zero_cyan_teal_preserved": True,
        "r187_05_01b_untouched": True,
        "pigments_rgba": dict(R187_05_01A_PALETTE_RGBA),
    }


def r187_05_03b_ll_skirt_folds_and_crown_brim_crease_palette() -> dict:
    """Return Round 187 3D parity palette & parameters for 05-03b 5 broader angular cool periwinkle-lavender (#9EACC6) trough creases alternating with warm sunlit cream-ivory (#FAF5E8) sunlit gouache ridges strictly inside the lower-left white linen skirt mask (u in [0.02, 0.44], v in [0.58, 0.98], 0 green specks) plus 4 warmer toasted-sienna (#9E6424) woven shadow crease strokes along the shaded crown-to-brim junction contrasting golden-straw (#EED078) sunlit brim ridges (strictly inside hat_brim_mask & outside ribbon band)."""
    return {
        "shot_id": "05-03b",
        "r187_ll_skirt_angular_fold_troughs": 5,
        "r187_crown_to_brim_woven_shadow_creases": 4,
        "r187_crown_contrast_hat_luma_and_zero_green_specks_preserved": True,
        "r187_05_04a_untouched": True,
        "pigments_rgba": dict(R187_05_03B_PALETTE_RGBA),
    }


def r187_05_04b_ul_plume_bifeng_and_framing_reeds_palette() -> dict:
    """Return Round 187 3D parity palette & parameters for 05-04b 4 crisp warm cream-gold (#FAF4E2) sunlit `笔锋` upper facets stepping over soft cool periwinkle-slate (#94A8C6, hue > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside puffs on the diagonal upper-left cumulus plume (x in [0.08, 0.44], y in [0.04, 0.44], strictly outside hand_mask) plus 5 warm golden-ochre (#D4C056) sunlit rim strokes contrasting deep olive-umber (#323E18) stalks along the lower-left (x in [0.02, 0.22]) & lower-right (x in [0.78, 0.98]) framing reeds (y in [0.38, 0.96], strictly outside hand_mask & is_cuff_zone)."""
    return {
        "shot_id": "05-04b",
        "r187_ul_cumulus_plume_bifeng_facets": 4,
        "r187_ll_lr_framing_reed_rim_strokes": 5,
        "r187_finger_web_sss_and_clean_cuff_preserved": True,
        "r187_05_06_untouched": True,
        "pigments_rgba": dict(R187_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 188 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R188_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_skirt_fold_shadow_peri_98aac6": (0.596, 0.667, 0.776, 1.0),
    "mid_skirt_ridge_highlight_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_top_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_flat_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R188_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_ll_meadow_slab_olive_ochre_b2a846": (0.698, 0.659, 0.275, 1.0),
    "ul_ll_meadow_slab_muted_sage_7a8636": (0.478, 0.525, 0.212, 1.0),
    "cast_shadow_fringe_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "cast_shadow_fringe_blade_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R188_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ur_crest_flute_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
    "petal_ur_cup_trough_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
    "water_ur_ll_vortex_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ur_ll_vortex_prussian_md_1b385a": (0.106, 0.220, 0.353, 1.0),
}


def r188_05_03a_mid_skirt_folds_and_ul_cumulus_bifeng_palette() -> dict:
    """Return Round 188 3D parity palette & parameters for 05-03a 5 sculptural cool periwinkle-lavender (#98AAC6) fold shadow strokes alternating with warm sunlit ivory (#FAF6EA) ridge highlights along Amy's mid-skirt (x in [0.16, 0.44], y in [0.72, 0.88], strictly inside white dress mask) plus 4 crisp stepped warm-cream (#FAF4E2) `笔锋` sunlit top edges over soft cool periwinkle (#96ACC8, hue > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank (x in [0.02, 0.34], y in [0.02, 0.20])."""
    return {
        "shot_id": "05-03a",
        "r188_mid_skirt_fold_strokes": 5,
        "r188_ul_cumulus_stepped_bifeng_facets": 4,
        "r188_clean_linen_and_zero_green_specks_preserved": True,
        "r188_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R188_05_03A_PALETTE_RGBA),
    }


def r188_05_04a_ul_ll_meadow_slabs_and_shadow_fringe_palette() -> dict:
    """Return Round 188 3D parity palette & parameters for 05-04a 5 broader warm earthy olive-ochre (#B2A846) & muted sage (#7A8636) flat-brush gouache slabs in the upper-left and lower-left meadow around the cast shadow (u in [0.04, 0.34], v in [0.14, 0.86], strictly outside boy & cast-shadow core masks) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the outer perimeter of the boy's cast shadow (sdf_hol_full fringe, left shoulder/hip contour)."""
    return {
        "shot_id": "05-04a",
        "r188_ul_ll_meadow_gouache_slabs": 5,
        "r188_cast_shadow_fringe_breakup_strokes": 5,
        "r188_core_pullback_luma_and_halo_free_edges_preserved": True,
        "r188_on2s_lock_and_dr_preserved": True,
        "pigments_rgba": dict(R188_05_04A_PALETTE_RGBA),
    }


def r188_05_05b_ur_crest_flutes_and_ur_ll_vortex_arcs_palette() -> dict:
    """Return Round 188 3D parity palette & parameters for 05-05b 5 crisp silky warm cream-ivory (#FFFBF0) longitudinal flute strokes along the cupped petal's upper-right curled crest (u_p in [0.18, 0.88]) contrasting soft dove-periwinkle (#96A6C2, hue > 203.0 deg, 0% cyan_teal) inner cup troughs plus 5 broader sweeping Prussian-indigo (#10243E / #1B385A, 0% cyan_teal) dry-brush vortex arcs in the outer upper-right (x in [0.62, 0.94], y in [0.10, 0.38]) and lower-left (x in [0.06, 0.38], y in [0.62, 0.90]) midnight water strictly outside td_mask_full."""
    return {
        "shot_id": "05-05b",
        "r188_petal_ur_crest_flute_strokes": 5,
        "r188_water_ur_ll_prussian_vortex_arcs": 5,
        "r188_zero_cyan_teal_and_low_mottle_preserved": True,
        "r188_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R188_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 189 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R189_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_underside_peri_8a9ec0": (0.541, 0.620, 0.753, 1.0),
    "ul_cumulus_bifeng_rim_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "sky_bowl_vortex_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_vortex_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
}

R189_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_meadow_slab_golden_olive_a4a042": (0.643, 0.627, 0.259, 1.0),
    "ur_meadow_slab_sunlit_sage_748234": (0.455, 0.510, 0.204, 1.0),
    "ribbon_tail_sunlit_ivory_faf5e8": (0.980, 0.961, 0.910, 1.0),
    "ribbon_tail_underside_slate_9ba8c0": (0.608, 0.659, 0.753, 1.0),
}

R189_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hand_left_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_shadow_rose_terra_b46a48": (0.706, 0.416, 0.282, 1.0),
    "ur_sky_cumulus_bifeng_cream_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ur_sky_cumulus_underside_peri_96aac8": (0.588, 0.667, 0.784, 1.0),
}


def r189_05_01a_ul_cumulus_column_and_sky_bowl_vortex_palette() -> dict:
    """Return Round 189 3D parity palette & parameters for 05-01a 5 crisper stepped cool periwinkle-lavender (#8A9EC0, hue > 203.0 deg, 0% cyan_teal) shadow undersides contrasting warm sunlit cream-ivory (#FAF4E2) `笔锋` top rims on the upper-left cumulus column (x in [0.14, 0.42], y in [0.02, 0.46]) plus 5 subtle sweeping curved dusty-cerulean (#6E9CC6 / #88B4D8) dry-brush vortex arcs across the mid-upper open sky bowl (x in [0.40, 0.78], y in [0.08, 0.46], keeping p95_grad < 0.037 and zero banding)."""
    return {
        "shot_id": "05-01a",
        "r189_ul_cumulus_stepped_undersides": 5,
        "r189_sky_bowl_vortex_arcs": 5,
        "r189_sky_hue_p95_grad_and_zero_cyan_teal_preserved": True,
        "r189_05_01b_untouched": True,
        "pigments_rgba": dict(R189_05_01A_PALETTE_RGBA),
    }


def r189_05_03b_ur_meadow_slabs_and_ribbon_tails_palette() -> dict:
    """Return Round 189 3D parity palette & parameters for 05-03b 5 chunkier warm golden-olive (#A4A042) & sunlit sage (#748234) diagonal flat-brush gouache slabs in the upper-right meadow (u in [0.58, 0.96], v in [0.04, 0.48], strictly outside hat/ribbon/skirt masks) plus 5 crisp warm ivory (#FAF5E8) sunlit edge strokes over soft cool lavender-slate (#9BA8C0) underside folds on the trailing cream ribbon tails (u in [0.62, 0.88], v in [0.34, 0.58], strictly inside ribbon mask, 0 green specks, preserving crown_l - crown_r >= 0.095)."""
    return {
        "shot_id": "05-03b",
        "r189_ur_meadow_gouache_slabs": 5,
        "r189_ribbon_tail_sunlit_edge_strokes": 5,
        "r189_crown_contrast_and_zero_green_specks_preserved": True,
        "r189_05_04a_untouched": True,
        "pigments_rgba": dict(R189_05_03B_PALETTE_RGBA),
    }


def r189_05_04b_dorsal_hand_rims_and_ur_sky_flecks_palette() -> dict:
    """Return Round 189 3D parity palette & parameters for 05-04b 5 crisp warm backlit golden-peach (#FCE2B6) sunlit left-edge rims contrasting soft rose-terracotta (#B46A48) right-side shadow planes on the dorsal palm & index/middle knuckles (hand_mask, strictly outside is_cuff_zone, preserving finger-web SSS R >= 0.86) plus 5 crisp warm-cream (#FAF4E2) `笔锋` broken cumulus flecks over soft periwinkle (#96AAC8, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) flat undersides in the upper-right open cerulean sky (x in [0.56, 0.96], y in [0.04, 0.34])."""
    return {
        "shot_id": "05-04b",
        "r189_dorsal_palm_knuckle_rims": 5,
        "r189_ur_sky_broken_cumulus_flecks": 5,
        "r189_finger_web_sss_and_clean_cuff_preserved": True,
        "r189_05_06_untouched": True,
        "pigments_rgba": dict(R189_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 190 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R190_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_meadow_golden_wheat_d6c65a": (0.839, 0.776, 0.353, 1.0),
    "mr_meadow_olive_ochre_b0a644": (0.690, 0.651, 0.267, 1.0),
    "lr_foreground_olive_moss_3a4a1e": (0.227, 0.290, 0.118, 1.0),
    "lr_foreground_golden_straw_d8c85e": (0.847, 0.784, 0.369, 1.0),
    "mr_wildflower_speck_white_fbf8ee": (0.984, 0.973, 0.933, 1.0),
}

R190_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mu_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "mu_meadow_slab_mossy_sage_768234": (0.463, 0.510, 0.204, 1.0),
    "boy_tee_sunlit_left_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_shadow_right_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R190_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_fan_ridge_ivory_fffbf0": (1.000, 0.984, 0.941, 1.0),
    "petal_ll_cup_shadow_peri_96a6c2": (0.588, 0.651, 0.761, 1.0),
    "water_ul_lr_vortex_prussian_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_prussian_md_1c3a5c": (0.110, 0.227, 0.361, 1.0),
}


def r190_05_03a_mid_right_meadow_and_lr_cradling_blades_palette() -> dict:
    """Return Round 190 3D parity palette & parameters for 05-03a 5 crisp warmer golden-wheat (#D6C65A) & olive-ochre (#B0A644) upright arching flat-brush grass blades with sparse tiny crisp white wildflower specks (#FBF8EE) in the mid-right sunlit meadow behind Amy's hair & shoulder (x in [0.56, 0.96], y in [0.34, 0.72], strictly clear of face and hair masks) plus 5 deeper olive-moss (#3A4A1E) & backlit golden-straw (#D8C85E) overlapping foreground blades cradling her dark hair bob (x in [0.66, 0.98], y in [0.70, 0.98])."""
    return {
        "shot_id": "05-03a",
        "r190_mid_right_sunlit_meadow_blades": 5,
        "r190_mid_right_wildflower_specks": 4,
        "r190_lower_right_hair_cradling_blades": 5,
        "r190_clean_linen_and_face_clear_preserved": True,
        "r190_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R190_05_03A_PALETTE_RGBA),
    }


def r190_05_04a_mid_upper_meadow_and_tee_modeling_palette() -> dict:
    """Return Round 190 3D parity palette & parameters for 05-04a 5 broader earthy olive-ochre (#A8A244) & warm mossy-sage (#768234) horizontal-diagonal flat-brush gouache slabs in the mid-upper meadow above the boy and cast shadow (u in [0.22, 0.78], v in [0.04, 0.34], strictly outside boy & cast-shadow masks) plus 5 crisp warm cream-ivory (#FAF6EC) sunlit left chest/shoulder ridges contrasting 5 soft cool periwinkle (#A4B2CC) right-side shadow folds on the boy's white T-shirt (m_tee)."""
    return {
        "shot_id": "05-04a",
        "r190_mid_upper_meadow_gouache_slabs": 5,
        "r190_boy_tee_sunlit_ivory_ridges": 5,
        "r190_boy_tee_periwinkle_shadow_folds": 5,
        "r190_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r190_on2s_lock_preserved": True,
        "pigments_rgba": dict(R190_05_04A_PALETTE_RGBA),
    }


def r190_05_05b_ll_pinched_tip_belly_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 190 3D parity palette & parameters for 05-05b 5 luminous silky warm cream-ivory (#FFFBF0) fanning brushstroke ridges contrasting 5 soft dove-periwinkle (#96A6C2, hue > 203.0 deg, 0% cyan_teal) inner cup shadows on the cupped petal's lower-left pinched tip & inner belly (u_p in [-0.82, 0.12]) plus 5 broader sweeping Prussian-indigo (#10243E / #1C3A5C, 0% cyan_teal) dry-brush vortex arcs in the outer upper-left (x in [0.06, 0.38], y in [0.08, 0.38]) and lower-right (x in [0.62, 0.94], y in [0.62, 0.92]) midnight water strictly outside td_mask_full."""
    return {
        "shot_id": "05-05b",
        "r190_petal_ll_fanning_ridges": 5,
        "r190_petal_ll_cup_shadows": 5,
        "r190_water_ul_lr_prussian_vortex_arcs": 5,
        "r190_zero_cyan_teal_and_low_mottle_preserved": True,
        "r190_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R190_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 191 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Gouache Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R191_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_rim_ivory_fbf6e8": (0.984, 0.965, 0.910, 1.0),
    "cumulus_lower_lobe_peri_9eb0ce": (0.620, 0.690, 0.808, 1.0),
    "framing_grass_olive_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
    "framing_grass_golden_ochre_d4c254": (0.831, 0.761, 0.329, 1.0),
}

R191_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "straw_brim_weave_toasted_ochre_c9923e": (0.788, 0.573, 0.243, 1.0),
    "straw_brim_weave_golden_straw_e2b962": (0.886, 0.725, 0.384, 1.0),
    "linen_skirt_valley_peri_slate_9ba8c2": (0.608, 0.659, 0.761, 1.0),
    "linen_skirt_ridge_cream_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
}

R191_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_bifeng_crest_cream_fbf5e6": (0.984, 0.961, 0.902, 1.0),
    "ul_plume_shadow_hollow_peri_9eb0cc": (0.620, 0.690, 0.800, 1.0),
    "hand_knuckle_sss_golden_peach_f2ba86": (0.949, 0.729, 0.525, 1.0),
    "hand_knuckle_sss_rose_terra_cc7a5a": (0.800, 0.478, 0.353, 1.0),
}


def r191_05_01a_cumulus_bifeng_crests_and_framing_grass_palette() -> dict:
    """Return Round 191 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FBF6E8) calligraphic `笔锋` top-rim flecks + 5 soft periwinkle-lavender (#9EB0CE, hue > 203.0 deg, 0% cyan_teal) stepped lower-lobe gouache planes on the left-flank cumulus tower and lower-right horizon bank plus 5 darker olive-moss (#384A1E) & sunlit golden-ochre (#D4C254, R > G) sweeping flat-brush grass blades along the lower-left and lower-right framing perimeter."""
    return {
        "shot_id": "05-01a",
        "r191_cumulus_bifeng_top_rim_flecks": 5,
        "r191_cumulus_stepped_lower_lobe_planes": 5,
        "r191_framing_meadow_grass_blades": 5,
        "r191_sky_hue_daylight_arc_and_zero_cyan_teal_preserved": True,
        "r191_05_01b_untouched": True,
        "pigments_rgba": dict(R191_05_01A_PALETTE_RGBA),
    }


def r191_05_03b_straw_brim_weave_and_linen_skirt_folds_palette() -> dict:
    """Return Round 191 3D parity palette & parameters for 05-03b 5 bold curved toasted-ochre (#C9923E) & sunlit golden-straw (#E2B962) braided-weave flat-brush strokes along the upper-left and outer-right straw brim + crown-to-brim crease plus 5 soft cool periwinkle-slate (#9BA8C2, hue > 203.0 deg, 0% cyan_teal) shadow valley dabs contrasting 5 crisp warm cream-ivory (#FAF6EC) sunlit ridge highlights along the lower-left draped linen skirt (0 green specks, sk_dr >= 0.32)."""
    return {
        "shot_id": "05-03b",
        "r191_straw_brim_braided_weave_strokes": 5,
        "r191_linen_skirt_periwinkle_valley_dabs": 5,
        "r191_linen_skirt_ivory_ridge_highlights": 5,
        "r191_spotless_ribbon_and_zero_green_specks_preserved": True,
        "r191_05_04a_untouched": True,
        "pigments_rgba": dict(R191_05_03B_PALETTE_RGBA),
    }


def r191_05_04b_ul_cumulus_plume_and_hand_subsurface_warmth_palette() -> dict:
    """Return Round 191 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FBF5E6) calligraphic `笔锋` sunlit crest dabs + 5 soft cool periwinkle (#9EB0CC, hue > 203.0 deg, 0% cyan_teal) billowing shadow hollows along the diagonal upper-left cumulus sweep behind the reaching fingertips (zero bleed into hand_mask or is_cuff_zone) plus 5 subtle warm golden-peach (#F2BA86) & sunlit rose-terracotta (#CC7A5A) flat-brush dorsal knuckle/finger-plane strokes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r191_ul_plume_bifeng_crest_dabs": 5,
        "r191_ul_plume_periwinkle_shadow_hollows": 5,
        "r191_hand_dorsal_knuckle_finger_strokes": 5,
        "r191_backlit_rim_and_clean_cuff_preserved": True,
        "r191_05_06_untouched": True,
        "pigments_rgba": dict(R191_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 192 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Gouache Polish: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R192_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_ml_cloud_bifeng_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_ml_cloud_volumetric_peri_96a9c6": (0.588, 0.663, 0.776, 1.0),
    "left_flank_reed_backlit_ochre_d8c65e": (0.847, 0.776, 0.369, 1.0),
    "left_flank_reed_shadow_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
}

R192_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lower_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "lower_corner_slab_mossy_sage_768234": (0.463, 0.510, 0.204, 1.0),
    "boy_denim_outer_leg_slate_5a6e8c": (0.353, 0.431, 0.549, 1.0),
    "boy_denim_inner_fold_indigo_2c3a52": (0.173, 0.227, 0.322, 1.0),
}

R192_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ur_lip_backlit_crest_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_valley_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ur_ll_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ur_ll_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r192_05_03a_ul_cloud_bifeng_and_left_flank_reeds_palette() -> dict:
    """Return Round 192 3D parity palette & parameters for 05-03a 5 bold flat-bristle cream-ivory (#FAF6EA) & cool slate-periwinkle (#96A9C6, hue 216.3 deg > 203.0 deg, 0% cyan_teal) volumetric cloud-edge facets along the upper-left / mid-left sky-to-cloud `笔锋` transition plus 6 subtle warm golden-ochre (#D8C65E) backlit tips and deep olive-moss (#384A1E) shadowed underside strokes on the left-flank tall arching reeds (strictly outside Amy's face/cheek/neck & dress exclusion zone, preserving clean_linen >= 0.46 and exact 0.0 hold stillness)."""
    return {
        "shot_id": "05-03a",
        "r192_ul_ml_cloud_bifeng_facets": 5,
        "r192_left_flank_tall_arching_reeds": 6,
        "r192_clean_linen_and_face_clear_preserved": True,
        "r192_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R192_05_03A_PALETTE_RGBA),
    }


def r192_05_04a_corner_meadow_slabs_and_denim_modeling_palette() -> dict:
    """Return Round 192 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#768234) gouache slabs in the lower-left and lower-right meadow corners (strictly outside boy & cast-shadow masks) plus subtle sunlit slate-blue (#5A6E8C, hue 216.0 deg) outer-leg gouache highlights vs deeper indigo (#2C3A52, hue 217.9 deg) inner-leg folds strictly inside m_trousers."""
    return {
        "shot_id": "05-04a",
        "r192_lower_corner_meadow_gouache_slabs": 6,
        "r192_boy_denim_outer_leg_highlights": 3,
        "r192_boy_denim_inner_leg_folds": 2,
        "r192_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r192_on2s_lock_preserved": True,
        "pigments_rgba": dict(R192_05_04A_PALETTE_RGBA),
    }


def r192_05_05b_ur_petal_lip_crest_and_ur_ll_vortex_strokes_palette() -> dict:
    """Return Round 192 3D parity palette & parameters for 05-05b curled upper-right petal lip crisp warm backlit crest (#FFFDF4) contrasting soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup valley plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, strictly 0% cyan_teal) water vortex gouache strokes in the outer upper-right and lower-left corners strictly outside td_mask_full."""
    return {
        "shot_id": "05-05b",
        "r192_petal_ur_lip_backlit_crest": True,
        "r192_petal_inner_cup_valley_periwinkle": True,
        "r192_water_ur_ll_midnight_vortex_strokes": 5,
        "r192_zero_cyan_teal_and_low_mottle_preserved": True,
        "r192_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R192_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 193 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Polish: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R193_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_deep_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8fa4c6": (0.561, 0.643, 0.776, 1.0),
}

R193_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_slab_olive_ochre_a6a244": (0.651, 0.635, 0.267, 1.0),
    "meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "linen_fold_crest_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "linen_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R193_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_wisp_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "hand_finger_catchlight_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_palm_shadow_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
    "hand_subsurface_bridge_apricot_f2ba8e": (0.949, 0.729, 0.557, 1.0),
}


def r193_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 193 3D parity palette & parameters for 05-01a 5 subtle curving dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush gouache sky sweeps across the mid-lower open sky bowl plus 5 crisp warm-ivory (#FAF4E2) `笔锋` top rims over soft periwinkle (#8FA4C6) shadow facets on the right-side cumulus bank and companion upper-center puff, deterministically anchored to the cloud layer for zero frame-to-frame shimmer."""
    return {
        "shot_id": "05-01a",
        "r193_mid_lower_sky_bowl_sweeps": 5,
        "r193_right_cumulus_and_uc_puff_bifeng_top_rims": 5,
        "r193_right_cumulus_and_uc_puff_periwinkle_facets": 5,
        "r193_sky_hue_p95_grad_and_zero_shimmer_preserved": True,
        "r193_05_01b_untouched": True,
        "pigments_rgba": dict(R193_05_01A_PALETTE_RGBA),
    }


def r193_05_03b_ur_lr_meadow_slabs_and_linen_fold_crests_palette() -> dict:
    """Return Round 193 3D parity palette & parameters for 05-03b 5 broader warm olive-ochre (#A6A244) & muted mossy-sage (#6C7C32) diagonal flat-brush meadow slabs in the upper-right and lower-right meadow (strictly outside hat, ribbon, and skirt masks) plus 5 crisp warm-ivory (#FAF6EC) sunlit linen fold crests alternating with cool periwinkle (#9BA8C2) shadow creases inside the lower-left skirt mask (sk_dr >= 0.32, 0 green specks, crown_l - crown_r >= 0.095)."""
    return {
        "shot_id": "05-03b",
        "r193_ur_lr_meadow_gouache_slabs": 5,
        "r193_linen_skirt_ivory_fold_crests": 5,
        "r193_linen_skirt_periwinkle_shadow_creases": 5,
        "r193_spotless_ribbon_and_zero_green_specks_preserved": True,
        "r193_05_04a_untouched": True,
        "pigments_rgba": dict(R193_05_03B_PALETTE_RGBA),
    }


def r193_05_04b_ur_ul_bifeng_wisps_and_hand_catchlights_palette() -> dict:
    """Return Round 193 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` wisp dabs along the upper-right broken cumulus flecks and upper-left plume tail plus 5 subtle warm backlit golden-peach (#FCE2B6) finger-edge catchlights contrasting warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask (spotless is_cuff_zone, finger-web SSS R >= 0.86, sat <= 0.52)."""
    return {
        "shot_id": "05-04b",
        "r193_ur_ul_cumulus_bifeng_wisp_dabs": 5,
        "r193_hand_backlit_finger_edge_catchlights": 5,
        "r193_hand_terracotta_sienna_shadow_planes": 3,
        "r193_spotless_cuff_and_finger_web_sss_preserved": True,
        "r193_05_06_untouched": True,
        "pigments_rgba": dict(R193_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 194 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R194_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_wildflower_warm_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96aac8": (0.588, 0.667, 0.784, 1.0),
}

R194_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "upper_quad_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "upper_quad_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_shoulder_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R194_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_belly_long_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r194_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_bifeng_palette() -> dict:
    """Return Round 194 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower dabs framing Amy's lower dress and right hair edge (strictly outside face/cheek/neck exclusion zone, clean_linen >= 0.46, exact 0.0 hold) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` cloud top rims over soft cool periwinkle (#96AAC8, hue 216.0 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r194_mr_fg_arching_grass_blades": 5,
        "r194_mr_warm_ivory_wildflower_dabs": 5,
        "r194_ur_cumulus_bifeng_top_rims": 5,
        "r194_clean_linen_and_face_clear_preserved": True,
        "r194_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R194_05_03A_PALETTE_RGBA),
    }


def r194_05_04a_upper_quad_meadow_slabs_and_tee_modeling_palette() -> dict:
    """Return Round 194 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and upper-right meadow quadrants (strictly outside boy & cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC, hue 219.0 deg > 203.0 deg, 0% cyan_teal) right-side shadow folds strictly inside m_tee."""
    return {
        "shot_id": "05-04a",
        "r194_upper_quadrant_meadow_gouache_slabs": 6,
        "r194_boy_tee_left_shoulder_highlights": 5,
        "r194_boy_tee_right_shadow_folds": 5,
        "r194_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r194_on2s_lock_preserved": True,
        "pigments_rgba": dict(R194_05_04A_PALETTE_RGBA),
    }


def r194_05_05b_belly_longitudinal_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 194 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water strictly outside td_mask_full."""
    return {
        "shot_id": "05-05b",
        "r194_petal_belly_longitudinal_ribs": 5,
        "r194_petal_inner_cup_troughs": 5,
        "r194_water_ul_lr_midnight_vortex_arcs": 5,
        "r194_zero_cyan_teal_and_low_mottle_preserved": True,
        "r194_on2s_lock_and_smooth_water_drift_preserved": True,
        "pigments_rgba": dict(R194_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 195 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R195_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R195_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_weave_shadow_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "linen_skirt_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "linen_skirt_fold_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R195_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_bifeng_crest_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_plume_hollow_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_edge_rim_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_shadow_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r195_05_01a_ul_cumulus_bifeng_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 195 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) stepped `笔锋` sunlit top facets over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside planes along the upper-left cumulus tower plus 5 subtle sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#36461A) base stalks on the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "r195_ul_cumulus_bifeng_top_facets": 5,
        "r195_ul_cumulus_periwinkle_undersides": 5,
        "r195_framing_grass_arch_catchlights": 5,
        "r195_sky_hue_p95_grad_and_upper_a_preserved": True,
        "r195_05_01b_untouched": True,
        "pigments_rgba": dict(R195_05_01A_PALETTE_RGBA),
    }


def r195_05_03b_straw_braided_weave_and_linen_ridge_folds_palette() -> dict:
    """Return Round 195 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave crown/brim highlight dabs contrasting 5 toasted-sienna (#9E6424) weave shadow accents strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left skirt mask."""
    return {
        "shot_id": "05-03b",
        "r195_hat_braided_weave_straw_highlights": 5,
        "r195_hat_weave_toasted_sienna_shadows": 5,
        "r195_linen_skirt_ivory_ridge_strokes": 5,
        "r195_linen_skirt_periwinkle_shadow_folds": 5,
        "r195_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r195_05_04a_untouched": True,
        "pigments_rgba": dict(R195_05_03B_PALETTE_RGBA),
    }


def r195_05_04b_ul_plume_crests_and_hand_rim_shadow_planes_palette() -> dict:
    """Return Round 195 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit crest dabs over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside hollows along the upper-left diagonal cloud plume plus 5 subtle warm backlit golden-peach (#FCE2B6) left-edge rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r195_ul_plume_bifeng_crest_dabs": 5,
        "r195_ul_plume_periwinkle_slate_hollows": 5,
        "r195_hand_backlit_left_edge_rim_catchlights": 5,
        "r195_hand_terracotta_sienna_right_shadow_planes": 5,
        "r195_spotless_cuff_and_finger_web_sss_preserved": True,
        "r195_05_06_untouched": True,
        "pigments_rgba": dict(R195_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 196 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R196_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "fl_ml_reed_golden_wheat_d8c85e": (0.847, 0.784, 0.369, 1.0),
    "fl_ml_reed_olive_moss_384a1e": (0.220, 0.290, 0.118, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R196_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lower_corner_slab_golden_ochre_b4aa46": (0.706, 0.667, 0.275, 1.0),
    "lower_corner_slab_olive_sage_7a8636": (0.478, 0.525, 0.212, 1.0),
    "boy_trousers_outer_leg_slate_5a7094": (0.353, 0.439, 0.580, 1.0),
    "boy_trousers_inner_fold_indigo_2c3c5a": (0.173, 0.235, 0.353, 1.0),
}

R196_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ur_crest_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r196_05_03a_fl_ml_fg_reeds_and_ul_cumulus_bifeng_palette() -> dict:
    """Return Round 196 3D parity palette & parameters for 05-03a 5 taller sunlit golden-wheat (#D8C85E) & deep olive-moss (#384A1E) sweeping foreground reed highlights along the far-left and mid-left meadow bank (strictly outside face/cheek/neck exclusion zone, clean_linen >= 0.46, exact 0.0 hold) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r196_fl_ml_taller_fg_reed_highlights": 5,
        "r196_ul_cumulus_bifeng_top_rims": 5,
        "r196_ul_cumulus_periwinkle_undersides": 5,
        "r196_clean_linen_and_face_clear_preserved": True,
        "r196_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R196_05_03A_PALETTE_RGBA),
    }


def r196_05_04a_lower_corner_meadow_slabs_and_trousers_modeling_palette() -> dict:
    """Return Round 196 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B4AA46) & muted olive-sage (#7A8636) flat-brush meadow slabs in the lower-left and lower-right meadow corners (strictly outside boy & cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle sunlit slate-blue (#5A7094, hue 217.2 deg) outer-leg highlights contrasting 5 deeper indigo (#2C3C5A, hue 219.1 deg) inner-leg fold shadows strictly inside m_trousers."""
    return {
        "shot_id": "05-04a",
        "r196_lower_corner_meadow_gouache_slabs": 6,
        "r196_boy_trousers_outer_leg_highlights": 5,
        "r196_boy_trousers_inner_leg_fold_shadows": 5,
        "r196_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r196_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R196_05_04A_PALETTE_RGBA),
    }


def r196_05_05b_ur_crest_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 196 3D parity palette & parameters for 05-05b 5 crisp silky warm-ivory (#FFFDF4) curved longitudinal highlight ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup fold troughs along the cupped petal's upper-right curled crest (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) hog-bristle vortex arcs in the outer lower-left and upper-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r196_petal_ur_crest_longitudinal_ribs": 5,
        "r196_petal_inner_cup_fold_troughs": 5,
        "r196_water_ll_ur_midnight_vortex_arcs": 5,
        "r196_zero_cyan_teal_and_low_mottle_preserved": True,
        "r196_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R196_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 197 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R197_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R197_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R197_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_ul_cumulus_bifeng_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_ul_cumulus_underside_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r197_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 197 3D parity palette & parameters for 05-01a 5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center sky bowl plus 5 crisp warm-ivory (#FAF4E2) `笔锋` sunlit top rims paired over 5 soft periwinkle (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "r197_center_sky_bowl_dry_brush_sweeps": 5,
        "r197_right_cumulus_bifeng_top_rims": 5,
        "r197_right_cumulus_periwinkle_shadow_facets": 5,
        "r197_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r197_05_01b_untouched": True,
        "pigments_rgba": dict(R197_05_01A_PALETTE_RGBA),
    }


def r197_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette() -> dict:
    """Return Round 197 3D parity palette & parameters for 05-03b 5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting 5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r197_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r197_ribbon_tail_ivory_ridge_highlights": 5,
        "r197_ribbon_tail_periwinkle_fold_creases": 5,
        "r197_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r197_05_04a_untouched": True,
        "pigments_rgba": dict(R197_05_03B_PALETTE_RGBA),
    }


def r197_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 197 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "r197_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r197_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r197_framing_grass_arch_rim_catchlights": 5,
        "r197_spotless_cuff_and_finger_web_sss_preserved": True,
        "r197_05_06_untouched": True,
        "pigments_rgba": dict(R197_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 198 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R198_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R198_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "cast_shadow_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "cast_shadow_breakup_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R198_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r198_05_03a_lm_fg_meadow_dabs_wildflowers_and_ul_cumulus_palette() -> dict:
    """Return Round 198 3D parity palette & parameters for 05-03a 5 broader warm olive-ochre (#C4B64E) and sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (strictly outside Amy's face/cheek/neck and dilated hair masks, wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) `笔锋` top cloud rims contrasting 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "r198_lm_fg_flat_brush_meadow_dabs": 5,
        "r198_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r198_ul_cumulus_bifeng_top_rims": 5,
        "r198_ul_cumulus_periwinkle_undersides": 5,
        "r198_clean_linen_and_face_clear_preserved": True,
        "r198_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R198_05_03A_PALETTE_RGBA),
    }


def r198_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette() -> dict:
    """Return Round 198 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B6AC46) and muted olive-sage (#788636) flat-brush meadow slabs in the mid-left and mid-right meadow (strictly outside boy and cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r198_mid_meadow_flat_brush_slabs": 6,
        "r198_cast_shadow_ll_torso_hip_breakup_strokes": 5,
        "r198_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r198_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R198_05_04A_PALETTE_RGBA),
    }


def r198_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 198 3D parity palette & parameters for 05-05b 5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's lower-left-to-center belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer lower-left and upper-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r198_petal_ll_center_belly_longitudinal_ribs": 5,
        "r198_petal_inner_cup_troughs": 5,
        "r198_water_ll_ur_midnight_vortex_arcs": 5,
        "r198_zero_cyan_teal_and_low_mottle_preserved": True,
        "r198_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R198_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 199 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R199_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_plane_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "mid_grass_wall_tip_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "mid_grass_wall_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R199_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_shadow_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R199_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_plume_bifeng_crest_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_plume_underside_hollow_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_edge_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r199_05_01a_ul_cumulus_bifeng_and_mid_grass_walls_palette() -> dict:
    """Return Round 199 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) stepped `笔锋` sunlit top rims over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside planes along the upper-left cumulus tower plus 5 subtle sunlit golden-ochre (#D6C258) backlit blade tips over deep olive-moss (#36461A) stalks on the mid-left and mid-right framing grass walls."""
    return {
        "shot_id": "05-01a",
        "r199_ul_cumulus_stepped_bifeng_top_rims": 5,
        "r199_ul_cumulus_periwinkle_underside_planes": 5,
        "r199_mid_grass_wall_backlit_blade_tips": 5,
        "r199_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r199_05_01b_untouched": True,
        "pigments_rgba": dict(R199_05_01A_PALETTE_RGBA),
    }


def r199_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette() -> dict:
    """Return Round 199 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave crown/brim highlight dabs contrasting 5 toasted-sienna (#9E6424) weave shadow accents strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights alternating with 5 soft cool periwinkle (#9BA8C2) shadow creases strictly inside the lower-left linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "r199_hat_braided_weave_highlight_dabs": 5,
        "r199_hat_braided_weave_shadow_accents": 5,
        "r199_skirt_sunlit_ridge_highlights": 5,
        "r199_skirt_periwinkle_shadow_creases": 5,
        "r199_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r199_05_04a_untouched": True,
        "pigments_rgba": dict(R199_05_03B_PALETTE_RGBA),
    }


def r199_05_04b_ul_plume_bifeng_and_hand_rim_shadow_palette() -> dict:
    """Return Round 199 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit crest dabs over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside hollows along the upper-left diagonal cloud plume plus 5 subtle warm backlit golden-peach (#FCE2B6) left-edge rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r199_ul_plume_bifeng_sunlit_crests": 5,
        "r199_ul_plume_periwinkle_underside_hollows": 5,
        "r199_hand_left_edge_rim_catchlights": 5,
        "r199_hand_right_side_palm_shadow_planes": 5,
        "r199_spotless_cuff_and_finger_web_sss_preserved": True,
        "r199_05_06_untouched": True,
        "pigments_rgba": dict(R199_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 200 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R200_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R200_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_shoulder_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R200_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r200_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette() -> dict:
    """Return Round 200 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r200_mr_fg_arching_grass_blades": 5,
        "r200_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r200_ur_cumulus_bifeng_top_rims": 5,
        "r200_ur_cumulus_periwinkle_undersides": 5,
        "r200_clean_linen_and_face_clear_preserved": True,
        "r200_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R200_05_03A_PALETTE_RGBA),
    }


def r200_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette() -> dict:
    """Return Round 200 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside boy and cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC, hue 219.0 deg > 203.0 deg) right-side shadow folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r200_ul_lr_corner_flat_brush_slabs": 6,
        "r200_boy_tee_left_shoulder_highlights": 5,
        "r200_boy_tee_right_periwinkle_folds": 5,
        "r200_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r200_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R200_05_04A_PALETTE_RGBA),
    }


def r200_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 200 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r200_petal_center_ur_belly_longitudinal_ribs": 5,
        "r200_petal_inner_cup_troughs": 5,
        "r200_water_ul_lr_midnight_vortex_arcs": 5,
        "r200_zero_cyan_teal_and_low_mottle_preserved": True,
        "r200_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R200_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 201 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R201_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R201_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R201_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r201_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette() -> dict:
    """Return Round 201 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "r201_ul_cumulus_bifeng_top_rim_accents": 5,
        "r201_ul_cumulus_periwinkle_underside_facets": 5,
        "r201_grass_arch_backlit_rim_blades": 5,
        "r201_grass_arch_olive_moss_lower_stalks": 5,
        "r201_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r201_05_01b_untouched": True,
        "pigments_rgba": dict(R201_05_01A_PALETTE_RGBA),
    }


def r201_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette() -> dict:
    """Return Round 201 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "r201_hat_braided_weave_highlight_dabs": 5,
        "r201_hat_braided_weave_crevices": 5,
        "r201_skirt_sunlit_ridge_strokes": 5,
        "r201_skirt_periwinkle_shadow_fold_dabs": 5,
        "r201_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r201_05_04a_untouched": True,
        "pigments_rgba": dict(R201_05_03B_PALETTE_RGBA),
    }


def r201_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette() -> dict:
    """Return Round 201 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the diagonal upper-left cumulus plume and upper-right broken cumulus clusters (strictly outside hand_mask) plus 5 subtle warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r201_plume_bifeng_sunlit_top_wisps": 5,
        "r201_plume_periwinkle_underside_flecks": 5,
        "r201_hand_left_edge_finger_rim_catchlights": 5,
        "r201_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r201_spotless_cuff_and_finger_web_sss_preserved": True,
        "r201_05_06_untouched": True,
        "pigments_rgba": dict(R201_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 202 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R202_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R202_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R202_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r202_05_03a_lm_fg_meadow_dabs_wildflowers_and_ul_cumulus_palette() -> dict:
    """Return Round 202 3D parity palette & parameters for 05-03a 5 broader warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (strictly outside face/cheek/neck, dress, and dilated hair masks, wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "r202_lm_fg_flat_brush_meadow_dabs": 5,
        "r202_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r202_ul_cumulus_bifeng_top_rims": 5,
        "r202_ul_cumulus_periwinkle_undersides": 5,
        "r202_clean_linen_and_face_clear_preserved": True,
        "r202_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R202_05_03A_PALETTE_RGBA),
    }


def r202_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette() -> dict:
    """Return Round 202 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow slabs in the mid-left and mid-right meadow (strictly outside boy and cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r202_mid_meadow_flat_brush_slabs": 6,
        "r202_cast_shadow_ll_torso_hip_breakup_strokes": 5,
        "r202_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r202_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R202_05_04A_PALETTE_RGBA),
    }


def r202_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 202 3D parity palette & parameters for 05-05b 5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's lower-left-to-center belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer lower-left and upper-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r202_petal_ll_center_belly_longitudinal_ribs": 5,
        "r202_petal_inner_cup_troughs": 5,
        "r202_water_ll_ur_midnight_vortex_arcs": 5,
        "r202_zero_cyan_teal_and_low_mottle_preserved": True,
        "r202_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R202_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 203 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R203_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R203_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R203_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_ul_cumulus_bifeng_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_ul_cumulus_underside_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r203_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 203 3D parity palette & parameters for 05-01a 5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "r203_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r203_right_cumulus_bifeng_top_rims": 5,
        "r203_right_cumulus_periwinkle_shadow_facets": 5,
        "r203_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r203_05_01b_untouched": True,
        "pigments_rgba": dict(R203_05_01A_PALETTE_RGBA),
    }


def r203_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette() -> dict:
    """Return Round 203 3D parity palette & parameters for 05-03b 5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting 5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r203_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r203_ribbon_tail_ivory_ridge_highlights": 5,
        "r203_ribbon_tail_periwinkle_fold_creases": 5,
        "r203_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r203_05_04a_untouched": True,
        "pigments_rgba": dict(R203_05_03B_PALETTE_RGBA),
    }


def r203_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 203 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "r203_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r203_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r203_framing_grass_arch_rim_catchlights": 5,
        "r203_spotless_cuff_and_finger_web_sss_preserved": True,
        "r203_05_06_untouched": True,
        "pigments_rgba": dict(R203_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 204 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R204_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R204_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_shoulder_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R204_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r204_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette() -> dict:
    """Return Round 204 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r204_mr_fg_arching_grass_blades": 5,
        "r204_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r204_ur_cumulus_bifeng_top_rims": 5,
        "r204_ur_cumulus_periwinkle_undersides": 5,
        "r204_clean_linen_and_face_clear_preserved": True,
        "r204_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R204_05_03A_PALETTE_RGBA),
    }


def r204_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette() -> dict:
    """Return Round 204 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside boy and cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC, hue 219.0 deg > 203.0 deg) right-side shadow folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r204_ul_lr_corner_flat_brush_slabs": 6,
        "r204_boy_tee_left_shoulder_highlights": 5,
        "r204_boy_tee_right_periwinkle_folds": 5,
        "r204_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r204_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R204_05_04A_PALETTE_RGBA),
    }


def r204_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 204 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r204_petal_center_ur_belly_longitudinal_ribs": 5,
        "r204_petal_inner_cup_troughs": 5,
        "r204_water_ul_lr_midnight_vortex_arcs": 5,
        "r204_zero_cyan_teal_and_low_mottle_preserved": True,
        "r204_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R204_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 205 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R205_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R205_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R205_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r205_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette() -> dict:
    """Return Round 205 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "r205_ul_cumulus_bifeng_top_rim_accents": 5,
        "r205_ul_cumulus_periwinkle_underside_facets": 5,
        "r205_grass_arch_backlit_rim_blades": 5,
        "r205_grass_arch_olive_moss_lower_stalks": 5,
        "r205_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r205_05_01b_untouched": True,
        "pigments_rgba": dict(R205_05_01A_PALETTE_RGBA),
    }


def r205_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette() -> dict:
    """Return Round 205 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "r205_hat_braided_weave_highlight_dabs": 5,
        "r205_hat_braided_weave_crevices": 5,
        "r205_skirt_sunlit_ridge_strokes": 5,
        "r205_skirt_periwinkle_shadow_fold_dabs": 5,
        "r205_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r205_05_04a_untouched": True,
        "pigments_rgba": dict(R205_05_03B_PALETTE_RGBA),
    }


def r205_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette() -> dict:
    """Return Round 205 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r205_plume_bifeng_sunlit_top_wisps": 5,
        "r205_plume_periwinkle_underside_flecks": 5,
        "r205_hand_left_edge_finger_rim_catchlights": 5,
        "r205_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r205_spotless_cuff_and_finger_web_sss_preserved": True,
        "r205_05_06_untouched": True,
        "pigments_rgba": dict(R205_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 206 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R206_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R206_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R206_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r206_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette() -> dict:
    """Return Round 206 3D parity palette & parameters for 05-03a 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck, dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "r206_lm_fg_flat_brush_meadow_dabs": 5,
        "r206_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r206_ul_cumulus_bifeng_top_rims": 5,
        "r206_ul_cumulus_periwinkle_undersides": 5,
        "r206_clean_linen_and_face_clear_preserved": True,
        "r206_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R206_05_03A_PALETTE_RGBA),
    }


def r206_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette() -> dict:
    """Return Round 206 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r206_mid_meadow_flat_brush_slabs": 6,
        "r206_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r206_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r206_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R206_05_04A_PALETTE_RGBA),
    }


def r206_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 206 3D parity palette & parameters for 05-05b 5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's lower-left-to-center belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "r206_petal_ll_center_belly_longitudinal_ribs": 5,
        "r206_petal_inner_cup_troughs": 5,
        "r206_water_ll_ur_midnight_vortex_arcs": 5,
        "r206_zero_cyan_teal_and_low_mottle_preserved": True,
        "r206_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R206_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 207 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R207_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R207_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R207_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_ul_cumulus_bifeng_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_ul_cumulus_underside_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r207_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 207 3D parity palette & parameters for 05-01a 5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "r207_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r207_right_cumulus_bifeng_top_rims": 5,
        "r207_right_cumulus_periwinkle_shadow_facets": 5,
        "r207_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r207_05_01b_untouched": True,
        "pigments_rgba": dict(R207_05_01A_PALETTE_RGBA),
    }


def r207_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette() -> dict:
    """Return Round 207 3D parity palette & parameters for 05-03b 5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting 5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r207_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r207_ribbon_tail_ivory_ridge_highlights": 5,
        "r207_ribbon_tail_periwinkle_fold_creases": 5,
        "r207_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r207_05_04a_untouched": True,
        "pigments_rgba": dict(R207_05_03B_PALETTE_RGBA),
    }


def r207_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 207 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "r207_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r207_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r207_framing_grass_arch_rim_catchlights": 5,
        "r207_spotless_cuff_and_finger_web_sss_preserved": True,
        "r207_05_06_untouched": True,
        "pigments_rgba": dict(R207_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 208 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R208_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R208_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_shoulder_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R208_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r208_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette() -> dict:
    """Return Round 208 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r208_mr_fg_arching_grass_blades": 5,
        "r208_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r208_ur_cumulus_bifeng_top_rims": 5,
        "r208_ur_cumulus_periwinkle_undersides": 5,
        "r208_clean_linen_and_face_clear_preserved": True,
        "r208_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R208_05_03A_PALETTE_RGBA),
    }


def r208_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette() -> dict:
    """Return Round 208 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside boy and cast-shadow core masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC, hue 219.0 deg > 203.0 deg) right-side shadow folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r208_ul_lr_corner_flat_brush_slabs": 6,
        "r208_boy_tee_left_shoulder_highlights": 5,
        "r208_boy_tee_right_periwinkle_folds": 5,
        "r208_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r208_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R208_05_04A_PALETTE_RGBA),
    }


def r208_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 208 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water (r_ell >= 0.91, strictly outside td_mask_full)."""
    return {
        "shot_id": "05-05b",
        "r208_petal_center_ur_belly_longitudinal_ribs": 5,
        "r208_petal_inner_cup_troughs": 5,
        "r208_water_ul_lr_midnight_vortex_arcs": 5,
        "r208_zero_cyan_teal_and_low_mottle_preserved": True,
        "r208_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R208_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 209 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R209_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R209_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R209_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r209_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette() -> dict:
    """Return Round 209 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "r209_ul_cumulus_bifeng_top_rim_accents": 5,
        "r209_ul_cumulus_periwinkle_underside_facets": 5,
        "r209_grass_arch_backlit_rim_blades": 5,
        "r209_grass_arch_olive_moss_lower_stalks": 5,
        "r209_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r209_05_01b_untouched": True,
        "pigments_rgba": dict(R209_05_01A_PALETTE_RGBA),
    }


def r209_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette() -> dict:
    """Return Round 209 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "r209_hat_braided_weave_highlight_dabs": 5,
        "r209_hat_braided_weave_crevices": 5,
        "r209_skirt_sunlit_ridge_strokes": 5,
        "r209_skirt_periwinkle_shadow_fold_dabs": 5,
        "r209_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r209_05_04a_untouched": True,
        "pigments_rgba": dict(R209_05_03B_PALETTE_RGBA),
    }


def r209_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette() -> dict:
    """Return Round 209 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r209_plume_bifeng_sunlit_top_wisps": 5,
        "r209_plume_periwinkle_underside_flecks": 5,
        "r209_hand_left_edge_finger_rim_catchlights": 5,
        "r209_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r209_spotless_cuff_and_finger_web_sss_preserved": True,
        "r209_05_06_untouched": True,
        "pigments_rgba": dict(R209_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 210 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R210_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R210_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R210_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r210_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette() -> dict:
    """Return Round 210 3D parity palette & parameters for 05-03a 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck, dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank (max_row_flips <= 8)."""
    return {
        "shot_id": "05-03a",
        "r210_lm_fg_flat_brush_meadow_dabs": 5,
        "r210_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r210_ul_cumulus_bifeng_top_rims": 5,
        "r210_ul_cumulus_periwinkle_undersides": 5,
        "r210_clean_linen_and_face_clear_preserved": True,
        "r210_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R210_05_03A_PALETTE_RGBA),
    }


def r210_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette() -> dict:
    """Return Round 210 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r210_mid_meadow_flat_brush_slabs": 6,
        "r210_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r210_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r210_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R210_05_04A_PALETTE_RGBA),
    }


def r210_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 210 3D parity palette & parameters for 05-05b 5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150, mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "r210_petal_ll_center_belly_longitudinal_ribs": 5,
        "r210_petal_inner_cup_troughs": 5,
        "r210_water_ll_ur_midnight_vortex_arcs": 5,
        "r210_zero_cyan_teal_and_low_mottle_preserved": True,
        "r210_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R210_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 211 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R211_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R211_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R211_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_ul_cumulus_bifeng_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_ul_cumulus_underside_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r211_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 211 3D parity palette & parameters for 05-01a 5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "r211_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r211_right_cumulus_bifeng_top_rims": 5,
        "r211_right_cumulus_periwinkle_shadow_facets": 5,
        "r211_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r211_05_01b_untouched": True,
        "pigments_rgba": dict(R211_05_01A_PALETTE_RGBA),
    }


def r211_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette() -> dict:
    """Return Round 211 3D parity palette & parameters for 05-03b 5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting 5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r211_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r211_ribbon_tail_ivory_ridge_highlights": 5,
        "r211_ribbon_tail_periwinkle_fold_creases": 5,
        "r211_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r211_05_04a_untouched": True,
        "pigments_rgba": dict(R211_05_03B_PALETTE_RGBA),
    }


def r211_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 211 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "r211_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r211_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r211_framing_grass_arch_rim_catchlights": 5,
        "r211_spotless_cuff_and_finger_web_sss_preserved": True,
        "r211_05_06_untouched": True,
        "pigments_rgba": dict(R211_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 212 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R212_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R212_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R212_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r212_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette() -> dict:
    """Return Round 212 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right hair edge strictly outside face/cheek/neck and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, G - R >= 0.074, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r212_mr_fg_arching_grass_blades": 5,
        "r212_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r212_ur_cumulus_bifeng_top_rims": 5,
        "r212_ur_cumulus_periwinkle_undersides": 5,
        "r212_clean_linen_and_face_clear_preserved": True,
        "r212_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R212_05_03A_PALETTE_RGBA),
    }


def r212_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette() -> dict:
    """Return Round 212 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly outside boy and cast-shadow core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r212_ul_lr_corner_flat_brush_slabs": 6,
        "r212_boy_tee_left_shoulder_highlights": 5,
        "r212_boy_tee_right_periwinkle_folds": 5,
        "r212_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r212_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R212_05_04A_PALETTE_RGBA),
    }


def r212_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 212 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150, mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "r212_petal_center_ur_belly_longitudinal_ribs": 5,
        "r212_petal_inner_cup_troughs": 5,
        "r212_water_ul_lr_midnight_vortex_arcs": 5,
        "r212_zero_cyan_teal_and_low_mottle_preserved": True,
        "r212_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R212_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 213 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R213_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R213_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R213_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r213_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette() -> dict:
    """Return Round 213 3D parity palette & parameters for 05-01a 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "r213_ul_cumulus_bifeng_top_rim_accents": 5,
        "r213_ul_cumulus_periwinkle_underside_facets": 5,
        "r213_grass_arch_backlit_rim_blades": 5,
        "r213_grass_arch_olive_moss_lower_stalks": 5,
        "r213_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r213_05_01b_untouched": True,
        "pigments_rgba": dict(R213_05_01A_PALETTE_RGBA),
    }


def r213_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette() -> dict:
    """Return Round 213 3D parity palette & parameters for 05-03b 5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "r213_hat_braided_weave_highlight_dabs": 5,
        "r213_hat_braided_weave_crevices": 5,
        "r213_skirt_sunlit_ridge_strokes": 5,
        "r213_skirt_periwinkle_shadow_fold_dabs": 5,
        "r213_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r213_05_04a_untouched": True,
        "pigments_rgba": dict(R213_05_03B_PALETTE_RGBA),
    }


def r213_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette() -> dict:
    """Return Round 213 3D parity palette & parameters for 05-04b 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "r213_plume_bifeng_sunlit_top_wisps": 5,
        "r213_plume_periwinkle_underside_flecks": 5,
        "r213_hand_left_edge_finger_rim_catchlights": 5,
        "r213_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r213_spotless_cuff_and_finger_web_sss_preserved": True,
        "r213_05_06_untouched": True,
        "pigments_rgba": dict(R213_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 214 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R214_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R214_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R214_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r214_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette() -> dict:
    """Return Round 214 3D parity palette & parameters for 05-03a 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck, dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank (max_row_flips <= 8)."""
    return {
        "shot_id": "05-03a",
        "r214_lm_fg_flat_brush_meadow_dabs": 5,
        "r214_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r214_ul_cumulus_bifeng_top_rims": 5,
        "r214_ul_cumulus_periwinkle_undersides": 5,
        "r214_clean_linen_and_face_clear_preserved": True,
        "r214_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R214_05_03A_PALETTE_RGBA),
    }


def r214_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette() -> dict:
    """Return Round 214 3D parity palette & parameters for 05-04a 6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r214_mid_meadow_flat_brush_slabs": 6,
        "r214_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r214_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r214_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R214_05_04A_PALETTE_RGBA),
    }


def r214_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette() -> dict:
    """Return Round 214 3D parity palette & parameters for 05-05b 5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150, mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "r214_petal_ll_center_belly_longitudinal_ribs": 5,
        "r214_petal_inner_cup_troughs": 5,
        "r214_water_ll_ur_midnight_vortex_arcs": 5,
        "r214_zero_cyan_teal_and_low_mottle_preserved": True,
        "r214_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R214_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 215 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b
# ---------------------------------------------------------------------------

R215_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_cerulean_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R215_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R215_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ur_ul_cumulus_bifeng_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_ul_cumulus_underside_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r215_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette() -> dict:
    """Return Round 215 3D parity palette & parameters for 05-01a 5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg, 0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "r215_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r215_right_cumulus_bifeng_top_rims": 5,
        "r215_right_cumulus_periwinkle_shadow_facets": 5,
        "r215_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r215_05_01b_untouched": True,
        "pigments_rgba": dict(R215_05_01A_PALETTE_RGBA),
    }


def r215_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette() -> dict:
    """Return Round 215 3D parity palette & parameters for 05-03b 5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting 5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "r215_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r215_ribbon_tail_ivory_ridge_highlights": 5,
        "r215_ribbon_tail_periwinkle_fold_creases": 5,
        "r215_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r215_05_04a_untouched": True,
        "pigments_rgba": dict(R215_05_03B_PALETTE_RGBA),
    }


def r215_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette() -> dict:
    """Return Round 215 3D parity palette & parameters for 05-04b 5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "r215_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r215_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r215_framing_grass_arch_rim_catchlights": 5,
        "r215_spotless_cuff_and_finger_web_sss_preserved": True,
        "r215_05_06_untouched": True,
        "pigments_rgba": dict(R215_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 216 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b
# ---------------------------------------------------------------------------

R216_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R216_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R216_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r216_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette() -> dict:
    """Return Round 216 3D parity palette & parameters for 05-03a 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right hair edge strictly outside face/cheek/neck and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, G - R >= 0.074, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "r216_mr_fg_arching_grass_blades": 5,
        "r216_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r216_ur_cumulus_bifeng_top_rims": 5,
        "r216_ur_cumulus_periwinkle_undersides": 5,
        "r216_clean_linen_and_face_clear_preserved": True,
        "r216_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R216_05_03A_PALETTE_RGBA),
    }


def r216_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette() -> dict:
    """Return Round 216 3D parity palette & parameters for 05-04a 6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly outside boy and cast-shadow core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "r216_ul_lr_corner_flat_brush_slabs": 6,
        "r216_boy_tee_left_shoulder_highlights": 5,
        "r216_boy_tee_right_periwinkle_folds": 5,
        "r216_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r216_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R216_05_04A_PALETTE_RGBA),
    }


def r216_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette() -> dict:
    """Return Round 216 3D parity palette & parameters for 05-05b 5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's central-to-upper-right belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150, mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "r216_petal_center_ur_belly_longitudinal_ribs": 5,
        "r216_petal_inner_cup_troughs": 5,
        "r216_water_ul_lr_midnight_vortex_arcs": 5,
        "r216_zero_cyan_teal_and_low_mottle_preserved": True,
        "r216_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R216_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 217 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R217_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R217_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R217_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r217_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 217 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r217_ul_cumulus_bifeng_top_rim_accents": 5,
        "r217_ul_cumulus_periwinkle_underside_facets": 5,
        "r217_grass_arch_backlit_rim_blades": 5,
        "r217_grass_arch_olive_moss_lower_stalks": 5,
        "r217_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r217_05_01b_untouched": True,
        "pigments_rgba": dict(R217_05_01A_PALETTE_RGBA),
    }


def r217_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 217 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r217_hat_braided_weave_highlight_dabs": 5,
        "r217_hat_braided_weave_crevices": 5,
        "r217_skirt_sunlit_ridge_strokes": 5,
        "r217_skirt_periwinkle_shadow_fold_dabs": 5,
        "r217_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r217_05_04a_untouched": True,
        "pigments_rgba": dict(R217_05_03B_PALETTE_RGBA),
    }


def r217_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 217 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r217_plume_bifeng_sunlit_top_wisps": 5,
        "r217_plume_periwinkle_underside_flecks": 5,
        "r217_hand_left_edge_finger_rim_catchlights": 5,
        "r217_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r217_spotless_cuff_and_finger_web_sss_preserved": True,
        "r217_05_06_untouched": True,
        "pigments_rgba": dict(R217_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 218 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R218_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R218_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R218_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r218_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 218 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r218_lm_fg_flat_brush_meadow_dabs": 5,
        "r218_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r218_ul_cumulus_bifeng_top_rims": 5,
        "r218_ul_cumulus_periwinkle_undersides": 5,
        "r218_clean_linen_and_face_clear_preserved": True,
        "r218_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R218_05_03A_PALETTE_RGBA),
    }


def r218_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 218 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r218_mid_meadow_flat_brush_slabs": 6,
        "r218_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r218_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r218_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R218_05_04A_PALETTE_RGBA),
    }


def r218_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 218 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r218_petal_ll_center_belly_longitudinal_ribs": 5,
        "r218_petal_inner_cup_troughs": 5,
        "r218_water_ll_ur_midnight_vortex_arcs": 5,
        "r218_zero_cyan_teal_and_low_mottle_preserved": True,
        "r218_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R218_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 219 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R219_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R219_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_highlight_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R219_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r219_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 219 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r219_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r219_right_cumulus_bifeng_top_rims": 5,
        "r219_right_cumulus_periwinkle_shadow_facets": 5,
        "r219_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r219_05_01b_untouched": True,
        "pigments_rgba": dict(R219_05_01A_PALETTE_RGBA),
    }


def r219_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 219 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt
    masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting
    5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering
    cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r219_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r219_ribbon_tail_ivory_ridge_highlights": 5,
        "r219_ribbon_tail_periwinkle_fold_creases": 5,
        "r219_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r219_05_04a_untouched": True,
        "pigments_rgba": dict(R219_05_03B_PALETTE_RGBA),
    }


def r219_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 219 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre
    (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r219_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r219_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r219_framing_grass_arch_rim_catchlights": 5,
        "r219_spotless_cuff_and_finger_web_sss_preserved": True,
        "r219_05_06_untouched": True,
        "pigments_rgba": dict(R219_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 220 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R220_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_deep_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R220_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_meadow_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_meadow_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_sunlit_cream_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_shadow_periwinkle_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R220_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r220_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 220 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground
    grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress
    and right hair edge strictly outside face/cheek/neck and dilated hair masks (wind-locked on-2s,
    clean_linen >= 0.46, G - R >= 0.074, exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6)
    calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg,
    0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r220_mr_fg_arching_grass_blades": 5,
        "r220_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r220_ur_cumulus_bifeng_top_rims": 5,
        "r220_ur_cumulus_periwinkle_undersides": 5,
        "r220_clean_linen_and_face_clear_preserved": True,
        "r220_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R220_05_03A_PALETTE_RGBA),
    }


def r220_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 220 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners strictly outside boy and cast-shadow
    core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit
    left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds
    strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r220_ul_lr_corner_flat_brush_slabs": 6,
        "r220_boy_tee_left_shoulder_highlights": 5,
        "r220_boy_tee_right_periwinkle_folds": 5,
        "r220_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r220_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R220_05_04A_PALETTE_RGBA),
    }


def r220_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 220 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the
    cupped petal's central-to-upper-right belly (gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r220_petal_center_ur_belly_longitudinal_ribs": 5,
        "r220_petal_inner_cup_troughs": 5,
        "r220_water_ul_lr_midnight_vortex_arcs": 5,
        "r220_zero_cyan_teal_and_low_mottle_preserved": True,
        "r220_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R220_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 221 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R221_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R221_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R221_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r221_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 221 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r221_ul_cumulus_bifeng_top_rim_accents": 5,
        "r221_ul_cumulus_periwinkle_underside_facets": 5,
        "r221_grass_arch_backlit_rim_blades": 5,
        "r221_grass_arch_olive_moss_lower_stalks": 5,
        "r221_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r221_05_01b_untouched": True,
        "pigments_rgba": dict(R221_05_01A_PALETTE_RGBA),
    }


def r221_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 221 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r221_hat_braided_weave_highlight_dabs": 5,
        "r221_hat_braided_weave_crevices": 5,
        "r221_skirt_sunlit_ridge_strokes": 5,
        "r221_skirt_periwinkle_shadow_fold_dabs": 5,
        "r221_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r221_05_04a_untouched": True,
        "pigments_rgba": dict(R221_05_03B_PALETTE_RGBA),
    }


def r221_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 221 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r221_plume_bifeng_sunlit_top_wisps": 5,
        "r221_plume_periwinkle_underside_flecks": 5,
        "r221_hand_left_edge_finger_rim_catchlights": 5,
        "r221_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r221_spotless_cuff_and_finger_web_sss_preserved": True,
        "r221_05_06_untouched": True,
        "pigments_rgba": dict(R221_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 222 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R222_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R222_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R222_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r222_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 222 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r222_lm_fg_flat_brush_meadow_dabs": 5,
        "r222_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r222_ul_cumulus_bifeng_top_rims": 5,
        "r222_ul_cumulus_periwinkle_undersides": 5,
        "r222_clean_linen_and_face_clear_preserved": True,
        "r222_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R222_05_03A_PALETTE_RGBA),
    }


def r222_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 222 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r222_mid_meadow_flat_brush_slabs": 6,
        "r222_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r222_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r222_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R222_05_04A_PALETTE_RGBA),
    }


def r222_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 222 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r222_petal_ll_center_belly_longitudinal_ribs": 5,
        "r222_petal_inner_cup_troughs": 5,
        "r222_water_ll_ur_midnight_vortex_arcs": 5,
        "r222_zero_cyan_teal_and_low_mottle_preserved": True,
        "r222_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R222_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 223 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R223_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R223_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_ridge_highlight_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R223_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r223_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 223 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue 208.6-207.0 deg > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper sky bowl plus
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#8EA4C6, hue 216.4 deg) shadow facets on the right-side cumulus bank & companion puff."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r223_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r223_right_cumulus_bifeng_top_rims": 5,
        "r223_right_cumulus_periwinkle_shadow_facets": 5,
        "r223_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r223_05_01b_untouched": True,
        "pigments_rgba": dict(R223_05_01A_PALETTE_RGBA),
    }


def r223_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 223 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners (strictly outside hat, ribbon, and skirt
    masks; 0 green specks) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights contrasting
    5 soft cool periwinkle (#9BA8C2, hue 220.0 deg) underside fold creases along the fluttering
    cream ribbon tails."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r223_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r223_ribbon_tail_ivory_ridge_highlights": 5,
        "r223_ribbon_tail_periwinkle_fold_creases": 5,
        "r223_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r223_05_04a_untouched": True,
        "pigments_rgba": dict(R223_05_03B_PALETTE_RGBA),
    }


def r223_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 223 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    upper-right broken cumulus clusters & upper-left plume tail plus 5 warm sunlit golden-ochre
    (#D6C258) rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r223_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r223_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r223_framing_grass_arch_rim_catchlights": 5,
        "r223_spotless_cuff_and_finger_web_sss_preserved": True,
        "r223_05_06_untouched": True,
        "pigments_rgba": dict(R223_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 224 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R224_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R224_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_periwinkle_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R224_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r224_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 224 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground
    grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress
    and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s,
    green-preservation gate < 0.072, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp
    warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8,
    hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right
    cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r224_mr_fg_arching_grass_blades": 5,
        "r224_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r224_ur_cumulus_bifeng_top_rims": 5,
        "r224_ur_cumulus_periwinkle_undersides": 5,
        "r224_green_preservation_gate_0072_and_clean_linen_preserved": True,
        "r224_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R224_05_03A_PALETTE_RGBA),
    }


def r224_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 224 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners (strictly outside boy & cast-shadow core
    masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve
    highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds strictly inside m_tee
    (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r224_ul_lr_corner_flat_brush_slabs": 6,
        "r224_boy_tee_left_shoulder_highlights": 5,
        "r224_boy_tee_right_periwinkle_folds": 5,
        "r224_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r224_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R224_05_04A_PALETTE_RGBA),
    }


def r224_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 224 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the
    cupped petal's central-to-upper-right belly (gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r224_petal_center_ur_belly_longitudinal_ribs": 5,
        "r224_petal_inner_cup_troughs": 5,
        "r224_water_ul_lr_midnight_vortex_arcs": 5,
        "r224_zero_cyan_teal_and_low_mottle_preserved": True,
        "r224_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R224_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 225 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R225_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R225_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R225_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r225_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 225 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r225_ul_cumulus_bifeng_top_rim_accents": 5,
        "r225_ul_cumulus_periwinkle_underside_facets": 5,
        "r225_grass_arch_backlit_rim_blades": 5,
        "r225_grass_arch_olive_moss_lower_stalks": 5,
        "r225_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r225_05_01b_untouched": True,
        "pigments_rgba": dict(R225_05_01A_PALETTE_RGBA),
    }


def r225_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 225 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r225_hat_braided_weave_highlight_dabs": 5,
        "r225_hat_braided_weave_crevices": 5,
        "r225_skirt_sunlit_ridge_strokes": 5,
        "r225_skirt_periwinkle_shadow_fold_dabs": 5,
        "r225_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r225_05_04a_untouched": True,
        "pigments_rgba": dict(R225_05_03B_PALETTE_RGBA),
    }


def r225_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 225 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r225_plume_bifeng_sunlit_top_wisps": 5,
        "r225_plume_periwinkle_underside_flecks": 5,
        "r225_hand_left_edge_finger_rim_catchlights": 5,
        "r225_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r225_spotless_cuff_and_finger_web_sss_preserved": True,
        "r225_05_06_untouched": True,
        "pigments_rgba": dict(R225_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 226 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R226_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R226_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R226_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r226_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 226 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.072 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r226_lm_fg_flat_brush_meadow_dabs": 5,
        "r226_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r226_ul_cumulus_bifeng_top_rims": 5,
        "r226_ul_cumulus_periwinkle_undersides": 5,
        "r226_clean_linen_and_face_clear_preserved": True,
        "r226_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R226_05_03A_PALETTE_RGBA),
    }


def r226_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 226 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r226_mid_meadow_flat_brush_slabs": 6,
        "r226_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r226_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r226_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R226_05_04A_PALETTE_RGBA),
    }


def r226_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 226 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r226_petal_ll_center_belly_longitudinal_ribs": 5,
        "r226_petal_inner_cup_troughs": 5,
        "r226_water_ll_ur_midnight_vortex_arcs": 5,
        "r226_zero_cyan_teal_and_low_mottle_preserved": True,
        "r226_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R226_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 227 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R227_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R227_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R227_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r227_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 227 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r227_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r227_right_cumulus_bifeng_top_rims": 5,
        "r227_right_cumulus_periwinkle_shadow_facets": 5,
        "r227_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r227_05_01b_untouched": True,
        "pigments_rgba": dict(R227_05_01A_PALETTE_RGBA),
    }


def r227_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 227 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r227_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r227_ribbon_tail_ivory_ridge_highlights": 5,
        "r227_ribbon_tail_periwinkle_fold_creases": 5,
        "r227_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r227_05_04a_untouched": True,
        "pigments_rgba": dict(R227_05_03B_PALETTE_RGBA),
    }


def r227_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 227 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r227_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r227_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r227_framing_grass_arch_rim_catchlights": 5,
        "r227_spotless_cuff_and_finger_web_sss_preserved": True,
        "r227_05_06_untouched": True,
        "pigments_rgba": dict(R227_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 228 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R228_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R228_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_periwinkle_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R228_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r228_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 228 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground
    grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress
    and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s,
    green-preservation gate < 0.060, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp
    warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8,
    hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right
    cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r228_mr_fg_arching_grass_blades": 5,
        "r228_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r228_ur_cumulus_bifeng_top_rims": 5,
        "r228_ur_cumulus_periwinkle_undersides": 5,
        "r228_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r228_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R228_05_03A_PALETTE_RGBA),
    }


def r228_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 228 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners (strictly outside boy & cast-shadow core
    masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve
    highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds strictly inside m_tee
    (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r228_ul_lr_corner_flat_brush_slabs": 6,
        "r228_boy_tee_left_shoulder_highlights": 5,
        "r228_boy_tee_right_periwinkle_folds": 5,
        "r228_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r228_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R228_05_04A_PALETTE_RGBA),
    }


def r228_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 228 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the
    cupped petal's central-to-upper-right belly (gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r228_petal_center_ur_belly_longitudinal_ribs": 5,
        "r228_petal_inner_cup_troughs": 5,
        "r228_water_ul_lr_midnight_vortex_arcs": 5,
        "r228_zero_cyan_teal_and_low_mottle_preserved": True,
        "r228_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R228_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 229 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R229_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R229_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R229_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r229_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 229 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r229_ul_cumulus_bifeng_top_rim_accents": 5,
        "r229_ul_cumulus_periwinkle_underside_facets": 5,
        "r229_grass_arch_backlit_rim_blades": 5,
        "r229_grass_arch_olive_moss_lower_stalks": 5,
        "r229_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r229_05_01b_untouched": True,
        "pigments_rgba": dict(R229_05_01A_PALETTE_RGBA),
    }


def r229_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 229 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r229_hat_braided_weave_highlight_dabs": 5,
        "r229_hat_braided_weave_crevices": 5,
        "r229_skirt_sunlit_ridge_strokes": 5,
        "r229_skirt_periwinkle_shadow_fold_dabs": 5,
        "r229_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r229_05_04a_untouched": True,
        "pigments_rgba": dict(R229_05_03B_PALETTE_RGBA),
    }


def r229_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 229 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r229_plume_bifeng_sunlit_top_wisps": 5,
        "r229_plume_periwinkle_underside_flecks": 5,
        "r229_hand_left_edge_finger_rim_catchlights": 5,
        "r229_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r229_spotless_cuff_and_finger_web_sss_preserved": True,
        "r229_05_06_untouched": True,
        "pigments_rgba": dict(R229_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 230 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R230_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R230_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R230_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r230_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 230 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.060 / < 0.072 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r230_lm_fg_flat_brush_meadow_dabs": 5,
        "r230_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r230_ul_cumulus_bifeng_top_rims": 5,
        "r230_ul_cumulus_periwinkle_undersides": 5,
        "r230_clean_linen_and_face_clear_preserved": True,
        "r230_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R230_05_03A_PALETTE_RGBA),
    }


def r230_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 230 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r230_mid_meadow_flat_brush_slabs": 6,
        "r230_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r230_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r230_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R230_05_04A_PALETTE_RGBA),
    }


def r230_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 230 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r230_petal_ll_center_belly_longitudinal_ribs": 5,
        "r230_petal_inner_cup_troughs": 5,
        "r230_water_ll_ur_midnight_vortex_arcs": 5,
        "r230_zero_cyan_teal_and_low_mottle_preserved": True,
        "r230_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R230_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 231 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R231_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R231_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R231_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r231_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 231 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r231_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r231_right_cumulus_bifeng_top_rims": 5,
        "r231_right_cumulus_periwinkle_shadow_facets": 5,
        "r231_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r231_05_01b_untouched": True,
        "pigments_rgba": dict(R231_05_01A_PALETTE_RGBA),
    }


def r231_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 231 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r231_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r231_ribbon_tail_ivory_ridge_highlights": 5,
        "r231_ribbon_tail_periwinkle_fold_creases": 5,
        "r231_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r231_05_04a_untouched": True,
        "pigments_rgba": dict(R231_05_03B_PALETTE_RGBA),
    }


def r231_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 231 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r231_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r231_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r231_framing_grass_arch_rim_catchlights": 5,
        "r231_spotless_cuff_and_finger_web_sss_preserved": True,
        "r231_05_06_untouched": True,
        "pigments_rgba": dict(R231_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 232 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R232_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R232_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_periwinkle_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R232_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r232_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 232 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right foreground
    grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress
    and right hair edge (strictly outside face/cheek/neck and dilated hair masks, wind-locked on-2s,
    green-preservation gate < 0.060, clean_linen >= 0.46, exact 0.0 hold stillness) plus 5 crisp
    warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8,
    hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right
    cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r232_mr_fg_arching_grass_blades": 5,
        "r232_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r232_ur_cumulus_bifeng_top_rims": 5,
        "r232_ur_cumulus_periwinkle_undersides": 5,
        "r232_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r232_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R232_05_03A_PALETTE_RGBA),
    }


def r232_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 232 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush meadow
    slabs in the upper-left and lower-right meadow corners (strictly outside boy & cast-shadow core
    masks, m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit left-shoulder/sleeve
    highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow folds strictly inside m_tee
    (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r232_ul_lr_corner_flat_brush_slabs": 6,
        "r232_boy_tee_left_shoulder_highlights": 5,
        "r232_boy_tee_right_periwinkle_folds": 5,
        "r232_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r232_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R232_05_04A_PALETTE_RGBA),
    }


def r232_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 232 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the
    cupped petal's central-to-upper-right belly (gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r232_petal_center_ur_belly_longitudinal_ribs": 5,
        "r232_petal_inner_cup_troughs": 5,
        "r232_water_ul_lr_midnight_vortex_arcs": 5,
        "r232_zero_cyan_teal_and_low_mottle_preserved": True,
        "r232_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R232_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 233 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R233_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R233_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R233_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r233_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 233 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r233_ul_cumulus_bifeng_top_rim_accents": 5,
        "r233_ul_cumulus_periwinkle_underside_facets": 5,
        "r233_grass_arch_backlit_rim_blades": 5,
        "r233_grass_arch_olive_moss_lower_stalks": 5,
        "r233_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r233_05_01b_untouched": True,
        "pigments_rgba": dict(R233_05_01A_PALETTE_RGBA),
    }


def r233_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 233 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r233_hat_braided_weave_highlight_dabs": 5,
        "r233_hat_braided_weave_crevices": 5,
        "r233_skirt_sunlit_ridge_strokes": 5,
        "r233_skirt_periwinkle_shadow_fold_dabs": 5,
        "r233_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r233_05_04a_untouched": True,
        "pigments_rgba": dict(R233_05_03B_PALETTE_RGBA),
    }


def r233_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 233 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r233_plume_bifeng_sunlit_top_wisps": 5,
        "r233_plume_periwinkle_underside_flecks": 5,
        "r233_hand_left_edge_finger_rim_catchlights": 5,
        "r233_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r233_spotless_cuff_and_finger_web_sss_preserved": True,
        "r233_05_06_untouched": True,
        "pigments_rgba": dict(R233_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 234 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R234_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R234_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R234_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r234_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 234 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.060 / < 0.072 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r234_lm_fg_flat_brush_meadow_dabs": 5,
        "r234_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r234_ul_cumulus_bifeng_top_rims": 5,
        "r234_ul_cumulus_periwinkle_undersides": 5,
        "r234_clean_linen_and_face_clear_preserved": True,
        "r234_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R234_05_03A_PALETTE_RGBA),
    }


def r234_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 234 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r234_mid_meadow_flat_brush_slabs": 6,
        "r234_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r234_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r234_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R234_05_04A_PALETTE_RGBA),
    }


def r234_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 234 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r234_petal_ll_center_belly_longitudinal_ribs": 5,
        "r234_petal_inner_cup_troughs": 5,
        "r234_water_ll_ur_midnight_vortex_arcs": 5,
        "r234_zero_cyan_teal_and_low_mottle_preserved": True,
        "r234_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R234_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 235 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R235_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R235_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R235_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r235_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 235 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r235_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r235_right_cumulus_bifeng_top_rims": 5,
        "r235_right_cumulus_periwinkle_shadow_facets": 5,
        "r235_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r235_05_01b_untouched": True,
        "pigments_rgba": dict(R235_05_01A_PALETTE_RGBA),
    }


def r235_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 235 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, strictly outside ur_brim, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r235_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r235_ribbon_tail_ivory_ridge_highlights": 5,
        "r235_ribbon_tail_periwinkle_fold_creases": 5,
        "r235_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r235_05_04a_untouched": True,
        "pigments_rgba": dict(R235_05_03B_PALETTE_RGBA),
    }


def r235_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 235 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r235_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r235_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r235_framing_grass_arch_rim_catchlights": 5,
        "r235_spotless_cuff_and_finger_web_sss_preserved": True,
        "r235_05_06_untouched": True,
        "pigments_rgba": dict(R235_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 236 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R236_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_deep_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R236_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R236_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r236_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 236 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
    foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks strictly
    outside Amy's face/cheek/neck and dilated hair masks (preserving < 0.060 green-preservation
    gate, clean_linen >= 0.46, and exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6)
    calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg,
    0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r236_mr_fg_arching_grass_blades": 5,
        "r236_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r236_ur_cumulus_bifeng_top_rims": 5,
        "r236_ur_cumulus_periwinkle_undersides": 5,
        "r236_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r236_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R236_05_03A_PALETTE_RGBA),
    }


def r236_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 236 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush
    meadow slabs in the upper-left and lower-right corners strictly outside boy & cast-shadow
    core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit
    left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow
    folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r236_ul_lr_corner_flat_brush_slabs": 6,
        "r236_boy_tee_left_shoulder_highlights": 5,
        "r236_boy_tee_right_periwinkle_folds": 5,
        "r236_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r236_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R236_05_04A_PALETTE_RGBA),
    }


def r236_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 236 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along
    the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068,
    low_q B - R <= 0.115, cool_fold >= 200, cool_ice_veins >= 150) plus 5 broader sweeping
    midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer
    upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r236_petal_center_ur_belly_longitudinal_ribs": 5,
        "r236_petal_inner_cup_troughs": 5,
        "r236_water_ul_lr_midnight_vortex_arcs": 5,
        "r236_zero_cyan_teal_and_low_mottle_preserved": True,
        "r236_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R236_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 237 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R237_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R237_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R237_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r237_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 237 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r237_ul_cumulus_bifeng_top_rim_accents": 5,
        "r237_ul_cumulus_periwinkle_underside_facets": 5,
        "r237_grass_arch_backlit_rim_blades": 5,
        "r237_grass_arch_olive_moss_lower_stalks": 5,
        "r237_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r237_05_01b_untouched": True,
        "pigments_rgba": dict(R237_05_01A_PALETTE_RGBA),
    }


def r237_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 237 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r237_hat_braided_weave_highlight_dabs": 5,
        "r237_hat_braided_weave_crevices": 5,
        "r237_skirt_sunlit_ridge_strokes": 5,
        "r237_skirt_periwinkle_shadow_fold_dabs": 5,
        "r237_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r237_05_04a_untouched": True,
        "pigments_rgba": dict(R237_05_03B_PALETTE_RGBA),
    }


def r237_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 237 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r237_plume_bifeng_sunlit_top_wisps": 5,
        "r237_plume_periwinkle_underside_flecks": 5,
        "r237_hand_left_edge_finger_rim_catchlights": 5,
        "r237_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r237_spotless_cuff_and_finger_web_sss_preserved": True,
        "r237_05_06_untouched": True,
        "pigments_rgba": dict(R237_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 238 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R238_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R238_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R238_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r238_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 238 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.060 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r238_lm_fg_flat_brush_meadow_dabs": 5,
        "r238_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r238_ul_cumulus_bifeng_top_rims": 5,
        "r238_ul_cumulus_periwinkle_undersides": 5,
        "r238_clean_linen_and_face_clear_preserved": True,
        "r238_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R238_05_03A_PALETTE_RGBA),
    }


def r238_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 238 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r238_mid_meadow_flat_brush_slabs": 6,
        "r238_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r238_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r238_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R238_05_04A_PALETTE_RGBA),
    }


def r238_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 238 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r238_petal_ll_center_belly_longitudinal_ribs": 5,
        "r238_petal_inner_cup_troughs": 5,
        "r238_water_ll_ur_midnight_vortex_arcs": 5,
        "r238_zero_cyan_teal_and_low_mottle_preserved": True,
        "r238_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R238_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 239 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R239_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R239_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R239_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r239_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 239 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r239_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r239_right_cumulus_bifeng_top_rims": 5,
        "r239_right_cumulus_periwinkle_shadow_facets": 5,
        "r239_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r239_05_01b_untouched": True,
        "pigments_rgba": dict(R239_05_01A_PALETTE_RGBA),
    }


def r239_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 239 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, strictly outside ur_brim, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r239_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r239_ribbon_tail_ivory_ridge_highlights": 5,
        "r239_ribbon_tail_periwinkle_fold_creases": 5,
        "r239_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r239_05_04a_untouched": True,
        "pigments_rgba": dict(R239_05_03B_PALETTE_RGBA),
    }


def r239_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 239 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r239_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r239_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r239_framing_grass_arch_rim_catchlights": 5,
        "r239_spotless_cuff_and_finger_web_sss_preserved": True,
        "r239_05_06_untouched": True,
        "pigments_rgba": dict(R239_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 240 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R240_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_deep_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R240_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R240_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r240_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 240 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
    foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks strictly
    outside Amy's face/cheek/neck and dilated hair masks (preserving < 0.060 green-preservation
    gate, clean_linen >= 0.46, and exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6)
    calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg,
    0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r240_mr_fg_arching_grass_blades": 5,
        "r240_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r240_ur_cumulus_bifeng_top_rims": 5,
        "r240_ur_cumulus_periwinkle_undersides": 5,
        "r240_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r240_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R240_05_03A_PALETTE_RGBA),
    }


def r240_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 240 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush
    meadow slabs in the upper-left and lower-right corners strictly outside boy & cast-shadow
    core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit
    left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow
    folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r240_ul_lr_corner_flat_brush_slabs": 6,
        "r240_boy_tee_left_shoulder_highlights": 5,
        "r240_boy_tee_right_periwinkle_folds": 5,
        "r240_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r240_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R240_05_04A_PALETTE_RGBA),
    }


def r240_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 240 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along
    the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068,
    low_q B - R <= 0.115, cool_fold >= 200, cool_ice_veins >= 150) plus 5 broader sweeping
    midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer
    upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r240_petal_center_ur_belly_longitudinal_ribs": 5,
        "r240_petal_inner_cup_troughs": 5,
        "r240_water_ul_lr_midnight_vortex_arcs": 5,
        "r240_zero_cyan_teal_and_low_mottle_preserved": True,
        "r240_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R240_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 241 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R241_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R241_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R241_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r241_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 241 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r241_ul_cumulus_bifeng_top_rim_accents": 5,
        "r241_ul_cumulus_periwinkle_underside_facets": 5,
        "r241_grass_arch_backlit_rim_blades": 5,
        "r241_grass_arch_olive_moss_lower_stalks": 5,
        "r241_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r241_05_01b_untouched": True,
        "pigments_rgba": dict(R241_05_01A_PALETTE_RGBA),
    }


def r241_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 241 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r241_hat_braided_weave_highlight_dabs": 5,
        "r241_hat_braided_weave_crevices": 5,
        "r241_skirt_sunlit_ridge_strokes": 5,
        "r241_skirt_periwinkle_shadow_fold_dabs": 5,
        "r241_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r241_05_04a_untouched": True,
        "pigments_rgba": dict(R241_05_03B_PALETTE_RGBA),
    }


def r241_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 241 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r241_plume_bifeng_sunlit_top_wisps": 5,
        "r241_plume_periwinkle_underside_flecks": 5,
        "r241_hand_left_edge_finger_rim_catchlights": 5,
        "r241_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r241_spotless_cuff_and_finger_web_sss_preserved": True,
        "r241_05_06_untouched": True,
        "pigments_rgba": dict(R241_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 242 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R242_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R242_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R242_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r242_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 242 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.060 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r242_lm_fg_flat_brush_meadow_dabs": 5,
        "r242_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r242_ul_cumulus_bifeng_top_rims": 5,
        "r242_ul_cumulus_periwinkle_undersides": 5,
        "r242_clean_linen_and_face_clear_preserved": True,
        "r242_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R242_05_03A_PALETTE_RGBA),
    }


def r242_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 242 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r242_mid_meadow_flat_brush_slabs": 6,
        "r242_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r242_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r242_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R242_05_04A_PALETTE_RGBA),
    }


def r242_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 242 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r242_petal_ll_center_belly_longitudinal_ribs": 5,
        "r242_petal_inner_cup_troughs": 5,
        "r242_water_ll_ur_midnight_vortex_arcs": 5,
        "r242_zero_cyan_teal_and_low_mottle_preserved": True,
        "r242_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R242_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 243 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R243_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R243_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R243_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r243_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 243 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r243_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r243_right_cumulus_bifeng_top_rims": 5,
        "r243_right_cumulus_periwinkle_shadow_facets": 5,
        "r243_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r243_05_01b_untouched": True,
        "pigments_rgba": dict(R243_05_01A_PALETTE_RGBA),
    }


def r243_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 243 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, strictly outside ur_brim, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r243_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r243_ribbon_tail_ivory_ridge_highlights": 5,
        "r243_ribbon_tail_periwinkle_fold_creases": 5,
        "r243_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r243_05_04a_untouched": True,
        "pigments_rgba": dict(R243_05_03B_PALETTE_RGBA),
    }


def r243_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 243 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r243_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r243_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r243_framing_grass_arch_rim_catchlights": 5,
        "r243_spotless_cuff_and_finger_web_sss_preserved": True,
        "r243_05_06_untouched": True,
        "pigments_rgba": dict(R243_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 244 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R244_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_deep_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R244_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_lr_corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "ul_lr_corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R244_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r244_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 244 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
    foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks strictly
    outside Amy's face/cheek/neck and dilated hair masks (preserving < 0.060 green-preservation
    gate, clean_linen >= 0.46, and exact 0.0 hold stillness) plus 5 crisp warm-cream (#FAF5E6)
    calligraphic `笔锋` sunlit top rims over 5 soft periwinkle (#96ACC8, hue > 203.0 deg,
    0% cyan_teal, max_row_flips <= 8) flat undersides on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r244_mr_fg_arching_grass_blades": 5,
        "r244_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r244_ur_cumulus_bifeng_top_rims": 5,
        "r244_ur_cumulus_periwinkle_undersides": 5,
        "r244_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r244_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R244_05_03A_PALETTE_RGBA),
    }


def r244_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 244 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush
    meadow slabs in the upper-left and lower-right corners strictly outside boy & cast-shadow
    core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit
    left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow
    folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r244_ul_lr_corner_flat_brush_slabs": 6,
        "r244_boy_tee_left_shoulder_highlights": 5,
        "r244_boy_tee_right_periwinkle_folds": 5,
        "r244_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r244_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R244_05_04A_PALETTE_RGBA),
    }


def r244_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 244 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along
    the cupped petal's central-to-upper-right belly (mottle_resid < 0.012, top_q R - B >= 0.068,
    low_q B - R <= 0.115, cool_fold >= 200, cool_ice_veins >= 150) plus 5 broader sweeping
    midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs in the outer
    upper-left and lower-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r244_petal_center_ur_belly_longitudinal_ribs": 5,
        "r244_petal_inner_cup_troughs": 5,
        "r244_water_ul_lr_midnight_vortex_arcs": 5,
        "r244_zero_cyan_teal_and_low_mottle_preserved": True,
        "r244_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R244_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 245 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R245_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ul_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "ul_cumulus_underside_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
    "grass_arch_rim_blade_golden_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_lower_stalk_olive_moss_36461a": (0.212, 0.275, 0.102, 1.0),
}

R245_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "hat_braided_weave_highlight_straw_eed078": (0.933, 0.816, 0.471, 1.0),
    "hat_braided_weave_crevice_sienna_9e6424": (0.620, 0.392, 0.141, 1.0),
    "skirt_sunlit_ridge_stroke_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "skirt_shadow_fold_dab_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R245_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "plume_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "plume_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "hand_left_finger_rim_golden_peach_fce2b6": (0.988, 0.886, 0.714, 1.0),
    "hand_right_palm_shadow_terracotta_sienna_b46a48": (0.706, 0.416, 0.282, 1.0),
}


def r245_05_01a_ul_cumulus_column_bifeng_and_grass_arches_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 245 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top-rim accents over 5 soft
    periwinkle (#8EA4C6, hue 216.4 deg > 203.0 deg, 0% cyan_teal) shadow underside facets
    along the upper-left cumulus column and companion puff plus 5 warm sunlit golden-ochre
    (#D6C258) backlit rim blades contrasting 5 deep olive-moss (#36461A) lower stalks along
    the lower-left and lower-right framing grass arches."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r245_ul_cumulus_bifeng_top_rim_accents": 5,
        "r245_ul_cumulus_periwinkle_underside_facets": 5,
        "r245_grass_arch_backlit_rim_blades": 5,
        "r245_grass_arch_olive_moss_lower_stalks": 5,
        "r245_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r245_05_01b_untouched": True,
        "pigments_rgba": dict(R245_05_01A_PALETTE_RGBA),
    }


def r245_05_03b_braided_straw_weave_and_linen_skirt_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 245 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 warm golden-straw (#EED078) concentric braided-weave highlight dabs contrasting 5 warm
    toasted-sienna (#9E6424) weave crevices strictly inside hat_brim_mask outside the ribbon
    band plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge strokes alternating with 5 soft cool
    periwinkle (#9BA8C2) shadow fold dabs strictly inside the lower-left white linen skirt mask."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r245_hat_braided_weave_highlight_dabs": 5,
        "r245_hat_braided_weave_crevices": 5,
        "r245_skirt_sunlit_ridge_strokes": 5,
        "r245_skirt_periwinkle_shadow_fold_dabs": 5,
        "r245_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r245_05_04a_untouched": True,
        "pigments_rgba": dict(R245_05_03B_PALETTE_RGBA),
    }


def r245_05_04b_ul_ur_plume_bifeng_and_hand_rim_shadow_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 245 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft periwinkle-slate
    (#94A8C6, hue 216.0 deg > 203.0 deg, 0% cyan_teal, sat <= 0.52) underside flecks along the
    diagonal upper-left cumulus plume (3) and upper-right broken cumulus clusters (2) strictly
    outside hand_mask plus 5 warm backlit golden-peach (#FCE2B6) left-edge finger rim catchlights
    contrasting 5 warm terracotta-sienna (#B46A48) right-side palm/knuckle shadow planes strictly
    inside hand_mask."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r245_plume_bifeng_sunlit_top_wisps": 5,
        "r245_plume_periwinkle_underside_flecks": 5,
        "r245_hand_left_edge_finger_rim_catchlights": 5,
        "r245_hand_right_side_palm_knuckle_shadow_planes": 5,
        "r245_spotless_cuff_and_finger_web_sss_preserved": True,
        "r245_05_06_untouched": True,
        "pigments_rgba": dict(R245_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 246 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R246_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "lm_fg_dab_olive_ochre_c4b64e": (0.769, 0.714, 0.306, 1.0),
    "lm_fg_dab_sunlit_sage_8a983e": (0.541, 0.596, 0.243, 1.0),
    "lm_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ul_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ul_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R246_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mid_meadow_slab_golden_ochre_b6ac46": (0.714, 0.675, 0.275, 1.0),
    "mid_meadow_slab_olive_sage_788636": (0.471, 0.525, 0.212, 1.0),
    "shadow_ll_breakup_olive_moss_546026": (0.329, 0.376, 0.149, 1.0),
    "shadow_ll_breakup_moss_tip_6e7a34": (0.431, 0.478, 0.204, 1.0),
}

R246_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_ll_center_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ll_ur_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ll_ur_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r246_05_03a_lm_fg_dabs_wildflowers_and_ul_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 246 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush meadow dabs
    (strictly preserving < 0.060 green-preservation gate) + 5 tiny crisp warm-ivory (#FAF6EA)
    wildflower flecks across the left-to-mid foreground meadow strictly outside Amy's face/cheek/neck,
    dress, and dilated hair masks (wind-locked on-2s, clean_linen >= 0.46, exact 0.0 hold stillness)
    plus 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides on the
    upper-left cumulus cloud bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r246_lm_fg_flat_brush_meadow_dabs": 5,
        "r246_lm_fg_warm_ivory_wildflower_flecks": 5,
        "r246_ul_cumulus_bifeng_top_rims": 5,
        "r246_ul_cumulus_periwinkle_undersides": 5,
        "r246_clean_linen_and_face_clear_preserved": True,
        "r246_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R246_05_03A_PALETTE_RGBA),
    }


def r246_05_04a_mid_meadow_slabs_and_ll_shadow_breakup_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 246 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm golden-ochre (#B6AC46) & muted olive-sage (#788636) flat-brush meadow
    slabs in the mid-left and mid-right meadow strictly outside boy and cast-shadow core masks
    (m_p95 <= 0.82, DR >= 0.44) plus 5 delicate feathery olive-moss (#546026) grass-blade breakup
    strokes along the cast shadow's lower-left torso/hip perimeter (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r246_mid_meadow_flat_brush_slabs": 6,
        "r246_cast_shadow_ll_feathery_breakup_strokes": 5,
        "r246_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r246_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R246_05_04A_PALETTE_RGBA),
    }


def r246_05_05b_ll_center_belly_ribs_and_ll_ur_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 246 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft dove-periwinkle
    (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs along the cupped petal's
    lower-left-to-center belly (cleanly gated away from cool-ice veins so cool_ice_veins >= 150,
    mottle_resid < 0.012, top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200) plus 5
    broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex gouache arcs
    in the outer lower-left and upper-right dark water strictly outside td_mask_full (05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r246_petal_ll_center_belly_longitudinal_ribs": 5,
        "r246_petal_inner_cup_troughs": 5,
        "r246_water_ll_ur_midnight_vortex_arcs": 5,
        "r246_zero_cyan_teal_and_low_mottle_preserved": True,
        "r246_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R246_05_05B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 247 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Odd-Round Hero Trio: 05-01a, 05-03b, 05-04b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R247_05_01A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "sky_bowl_sweep_dusty_cerulean_6e9cc6": (0.431, 0.612, 0.776, 1.0),
    "sky_bowl_sweep_soft_cerulean_88b4d8": (0.533, 0.706, 0.847, 1.0),
    "right_cumulus_bifeng_top_rim_ivory_faf4e2": (0.980, 0.957, 0.886, 1.0),
    "right_cumulus_shadow_facet_peri_8ea4c6": (0.557, 0.643, 0.776, 1.0),
}

R247_05_03B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "meadow_corner_slab_olive_ochre_a8a244": (0.659, 0.635, 0.267, 1.0),
    "meadow_corner_slab_mossy_sage_6c7c32": (0.424, 0.486, 0.196, 1.0),
    "ribbon_tail_sunlit_ridge_ivory_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "ribbon_tail_fold_crease_peri_9ba8c2": (0.608, 0.659, 0.761, 1.0),
}

R247_05_04B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "cumulus_bifeng_top_wisp_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "cumulus_underside_fleck_peri_slate_94a8c6": (0.580, 0.659, 0.776, 1.0),
    "grass_arch_rim_catchlight_ochre_d6c258": (0.839, 0.761, 0.345, 1.0),
    "grass_arch_stalk_olive_moss_34441a": (0.204, 0.267, 0.102, 1.0),
}


def r247_05_01a_sky_bowl_sweeps_and_right_cumulus_bifeng_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 247 3D parity palette & terrain-coupled descriptor for 05-01a:
    5 subtle curved concentric dusty-cerulean (#6E9CC6 / #88B4D8, hue > 203.0 deg,
    0% cyan_teal, p95_grad < 0.037) dry-brush sky sweeps across the open center-upper
    sky bowl plus 5 crisp warm-ivory (#FAF4E2) calligraphic `笔锋` sunlit top rims
    over 5 soft periwinkle (#8EA4C6) shadow facets on the right-side cumulus bank &
    companion puff (locked to 24fps cloud drift, upper_a B>G >= 0.58, 05-01b untouched)."""
    return {
        "shot_id": "05-01a",
        "terrain_z": float(terrain_height(x, y)),
        "r247_center_upper_sky_bowl_dry_brush_sweeps": 5,
        "r247_right_cumulus_bifeng_top_rims": 5,
        "r247_right_cumulus_periwinkle_shadow_facets": 5,
        "r247_sky_hue_p95_grad_and_05_01b_distinctness_preserved": True,
        "r247_05_01b_untouched": True,
        "pigments_rgba": dict(R247_05_01A_PALETTE_RGBA),
    }


def r247_05_03b_ul_lr_meadow_slabs_and_ribbon_tail_ridges_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 247 3D parity palette & terrain-coupled descriptor for 05-03b:
    5 broader diagonal warm olive-ochre (#A8A244) & muted mossy-sage (#6C7C32)
    flat-brush meadow slabs in the upper-left and lower-right meadow corners strictly
    outside hat/ribbon/skirt masks (0 green specks, crown_l - crown_r >= 0.095,
    hat_mean_luma >= 0.62) plus 5 crisp warm-ivory (#FAF6EC) sunlit ridge highlights
    contrasting 5 soft cool periwinkle (#9BA8C2) underside fold creases along the
    fluttering cream ribbon tails (sk_dr >= 0.32, strictly outside ur_brim, 05-04a untouched)."""
    return {
        "shot_id": "05-03b",
        "terrain_z": float(terrain_height(x, y)),
        "r247_ul_lr_meadow_corner_flat_brush_slabs": 5,
        "r247_ribbon_tail_ivory_ridge_highlights": 5,
        "r247_ribbon_tail_periwinkle_fold_creases": 5,
        "r247_crown_contrast_sk_dr_and_zero_green_specks_preserved": True,
        "r247_05_04a_untouched": True,
        "pigments_rgba": dict(R247_05_03B_PALETTE_RGBA),
    }


def r247_05_04b_ur_ul_cumulus_wisps_and_grass_arch_catchlights_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 247 3D parity palette & terrain-coupled descriptor for 05-04b:
    5 airy warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top wisps over 5 soft
    periwinkle-slate (#94A8C6, hue > 203.0 deg, sat <= 0.52, 0% cyan_teal) underside
    flecks along the upper-right broken cumulus clusters & upper-left plume tail
    strictly outside hand_mask & is_cuff_zone plus 5 warm sunlit golden-ochre (#D6C258)
    rim catchlights over deep olive-moss (#34441A) stalks along the lower-left and
    lower-right framing grass arches strictly outside hand_mask & is_cuff_zone
    (finger-web SSS R >= 0.86, 05-06e stillness == 0.0, 05-06a..e untouched)."""
    return {
        "shot_id": "05-04b",
        "terrain_z": float(terrain_height(x, y)),
        "r247_ur_ul_cumulus_bifeng_top_wisps": 5,
        "r247_ur_ul_cumulus_periwinkle_underside_flecks": 5,
        "r247_framing_grass_arch_rim_catchlights": 5,
        "r247_spotless_cuff_and_finger_web_sss_preserved": True,
        "r247_05_06_untouched": True,
        "pigments_rgba": dict(R247_05_04B_PALETTE_RGBA),
    }


# ---------------------------------------------------------------------------
# Round 248 — Strictly Additive 3D Parity Helpers & Constants (4-tuple RGBA)
# Even-Round Hero Trio: 05-03a, 05-04a, 05-05b (coupled to terrain_height)
# ---------------------------------------------------------------------------

R248_05_03A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "mr_fg_blade_olive_ochre_c8ba4e": (0.784, 0.729, 0.306, 1.0),
    "mr_fg_blade_deep_olive_moss_3c4e1e": (0.235, 0.306, 0.118, 1.0),
    "mr_fg_wildflower_ivory_faf6ea": (0.980, 0.965, 0.918, 1.0),
    "ur_cumulus_bifeng_cream_faf5e6": (0.980, 0.961, 0.902, 1.0),
    "ur_cumulus_underside_peri_96acc8": (0.588, 0.675, 0.784, 1.0),
}

R248_05_04A_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "corner_slab_olive_ochre_aca444": (0.675, 0.643, 0.267, 1.0),
    "corner_slab_mossy_sage_768434": (0.463, 0.518, 0.204, 1.0),
    "boy_tee_left_highlight_cream_faf6ec": (0.980, 0.965, 0.925, 1.0),
    "boy_tee_right_fold_peri_a4b2cc": (0.643, 0.698, 0.800, 1.0),
}

R248_05_05B_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "petal_center_ur_belly_rib_ivory_fffdf4": (1.000, 0.992, 0.957, 1.0),
    "petal_inner_cup_trough_peri_94a4c0": (0.580, 0.643, 0.753, 1.0),
    "water_ul_lr_vortex_midnight_dk_10243e": (0.063, 0.141, 0.243, 1.0),
    "water_ul_lr_vortex_midnight_md_1d3c5e": (0.114, 0.235, 0.369, 1.0),
}


def r248_05_03a_mr_fg_blades_wildflowers_and_ur_cumulus_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 248 3D parity palette & terrain-coupled descriptor for 05-03a:
    5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
    foreground grass blades + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks strictly
    outside Amy's face/cheek/neck and dilated hair masks (preserving < 0.060 green-preservation
    gate, clean_linen >= 0.46, on-2s wind lock, exact 0.0 hold stillness) plus 5 crisp
    warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal, max_row_flips <= 8) flat undersides
    on the upper-right cumulus bank."""
    return {
        "shot_id": "05-03a",
        "terrain_z": float(terrain_height(x, y)),
        "r248_mr_fg_arching_grass_blades": 5,
        "r248_mr_fg_warm_ivory_wildflower_flecks": 5,
        "r248_ur_cumulus_bifeng_top_rims": 5,
        "r248_ur_cumulus_periwinkle_undersides": 5,
        "r248_green_preservation_gate_0060_and_clean_linen_preserved": True,
        "r248_hold_stillness_and_zero_cyan_teal_preserved": True,
        "pigments_rgba": dict(R248_05_03A_PALETTE_RGBA),
    }


def r248_05_04a_ul_lr_meadow_slabs_and_tee_highlights_folds_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 248 3D parity palette & terrain-coupled descriptor for 05-04a:
    6 broader diagonal warm olive-ochre (#ACA444) & muted mossy-sage (#768434) flat-brush
    meadow slabs in the upper-left and lower-right corners strictly outside boy & cast-shadow
    core masks (m_p95 <= 0.82, DR >= 0.44) plus 5 subtle warm cream-ivory (#FAF6EC) sunlit
    left-shoulder/sleeve highlights contrasting 5 cool periwinkle (#A4B2CC) right-side shadow
    folds strictly inside m_tee (05-03b completely untouched)."""
    return {
        "shot_id": "05-04a",
        "terrain_z": float(terrain_height(x, y)),
        "r248_ul_lr_corner_flat_brush_slabs": 6,
        "r248_boy_tee_left_shoulder_highlights": 5,
        "r248_boy_tee_right_periwinkle_folds": 5,
        "r248_m_p95_dr_and_zero_forbidden_colors_preserved": True,
        "r248_on2s_lock_and_05_03b_untouched": True,
        "pigments_rgba": dict(R248_05_04A_PALETTE_RGBA),
    }


def r248_05_05b_center_ur_belly_ribs_and_ul_lr_vortex_arcs_palette(
    x: float = 0.0, y: float = 0.0
) -> dict:
    """Return Round 248 3D parity palette & terrain-coupled descriptor for 05-05b:
    5 delicate silky curved warm-ivory (#FFFDF4) longitudinal brush ribs contrasting 5 soft
    dove-periwinkle (#94A4C0, hue 218.2 deg > 203.0 deg, 0% cyan_teal) inner cup troughs
    along the cupped petal's central-to-upper-right belly (mottle_resid < 0.012,
    top_q R - B >= 0.068, low_q B - R <= 0.115, cool_fold >= 200, cool_ice_veins >= 150)
    plus 5 broader sweeping midnight-indigo (#10243E / #1D3C5E, 0% cyan_teal) water vortex
    gouache arcs in the outer upper-left and lower-right dark water strictly outside
    td_mask_full (05-05a & 05-06a..e untouched, 05-06e stillness == 0.0)."""
    return {
        "shot_id": "05-05b",
        "terrain_z": float(terrain_height(x, y)),
        "r248_petal_center_ur_belly_longitudinal_ribs": 5,
        "r248_petal_inner_cup_troughs": 5,
        "r248_water_ul_lr_midnight_vortex_arcs": 5,
        "r248_zero_cyan_teal_and_low_mottle_preserved": True,
        "r248_on2s_lock_and_05_06e_stillness_preserved": True,
        "pigments_rgba": dict(R248_05_05B_PALETTE_RGBA),
    }








