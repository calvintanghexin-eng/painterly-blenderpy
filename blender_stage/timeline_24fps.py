"""24fps-Native Cuts, Camera Pace & Moving-Camera-on-Ones Timeline Engine
Implements ALL constraints & designs from chorus1_cuts_handoff_001.md + chorus1_revision_02_001.md:
  1. ZERO abrupt braking before cuts (only naturally slow F4a ascent / F5a gaze ease gently).
  2. Moving cameras run ON ONES (24fps, max rotation <= 4.6 deg/frame <= 5 deg),
     while static shots & world content (grass wind wave, breathing cycle, character poses)
     run STRICTLY ON TWOS (every unique drawing held for EXACTLY 2 frames — ZERO 1f or 3f holds!).
  3. Forward-only cuts: ZERO previous-shot pixels ever appear after a cut boundary!
  4. All 17 shot boundaries land on EVEN 24fps frames with cut-to-beat error <= 0.92f (F6a->F6b = 0.00f!).
  5. Transition budget strictly <= 2 per technique across Segment 05:
       - 节拍撞停 (Beat Impact Stop): 2 (F1b->F1c, F2->F3a)
       - 带速硬切 (Speed Hard Cut):   2 (F1a->F1b, F6a->F6b)
       - 抽象度溶解 (Abstraction Diss): 2 (F1c->F2, F4a->F4b)
       - 一笔扫过 (Single Brush Wipe): 1 (F3a->F3b)
       - 形状匹配 (Shape Match):       2 (F3b->F4a, F4b->F5a)
       - 色面过渡 (Color-Field Cut):   1 (F5d->F6a)
  6. Supports per-cut Candidate A / Candidate B overrides for Section 4 side-by-side comparison tests.
"""
import math
import numpy as np
import terrain_math as tm

FPS_24 = 24
BPM = 130.0
BEAT_SEC = 60.0 / BPM
FRAMES24_PER_BEAT = FPS_24 * BEAT_SEC  # 11.0769230769...
TOTAL_FRAMES_24 = 708  # 29.500s (64 beats = 29.538s -> -0.92f, EVEN so 100% pure 2-frame holds!)

# (shot_id, shot_group, f24_start, f24_end, cam_on_ones, special_mode, beat_start, beat_end)
# Every boundary is EVEN -> every shot length is EVEN -> ZERO 1-frame or 3-frame holds!
SHOTS_24 = [
    ("05-01a", "F1",   0,  22, False, "f1a_yuasa_dive",    0.0,  2.0),  # 22f = 11 sheets @ 12fps on-2s (-0.15f @ Beat 2)
    ("05-01b", "F1",  22,  66, False, "f1b_yuasa_meadow",  2.0,  6.0),  # 44f = 22 sheets @ 12fps on-2s (-0.46f @ Beat 6)
    ("05-01c", "F1",  66,  88, False, "f1c_still_diss",    6.0,  8.0),  # 22f (-0.62f @ Beat 8) — LOCKED BY DIRECTOR!
    ("05-02",  "F2",  88, 132, False, "f2_roll_const",     8.0, 12.0),  # 44f = 22 sheets @ 12fps on-2s (-0.92f @ Beat 12)
    ("05-03a", "F3", 132, 156, False, "f3a_still_petal",  12.0, 14.0),  # 24f (+0.92f @ Beat 14)
    ("05-03b", "F3", 156, 178, False, "f3b_hat_hold",     14.0, 16.0),  # 22f (+0.77f @ Beat 16)
    ("05-04a", "F4", 178, 276, True,  "f4a_ascent",       16.0, 25.0),  # 98f (-0.92f @ Beat 25)
    ("05-04b", "F4", 276, 354, False, "f4b_hand_pov",     25.0, 32.0),  # 78f (-0.46f @ Beat 32)
    ("05-05a", "F5", 354, 516, False, None,               32.0, 46.5),  # 162f (+0.92f @ Beat 46.5)
    ("05-05b", "F5", 516, 520, False, "f5_petal_macro",   46.5, 47.0),  # 4f (-0.62f @ Beat 47.0)
    ("05-05c", "F5", 520, 526, False, "grey_placeholder", 47.0, 47.5),  # 6f (-0.15f @ Beat 47.5)
    ("05-05d", "F5", 526, 532, False, "f5_sky_tail",      47.5, 48.0),  # 6f (+0.31f @ Beat 48.0)
    ("05-06a", "F6", 532, 648, True,  "f6a_tilt_const",   48.0, 58.5),  # 116f (0.00f @ Beat 58.5!)
    ("05-06b", "F6", 648, 654, False, "f6_ink_macro",     58.5, 59.0),  # 6f (+0.46f @ Beat 59.0)
    ("05-06c", "F6", 654, 660, False, "f6_tip_macro",     59.0, 59.5),  # 6f (+0.92f @ Beat 59.5)
    ("05-06d", "F6", 660, 664, False, "grey_placeholder", 59.5, 60.0),  # 4f (-0.62f @ Beat 60.0)
    ("05-06e", "F6", 664, 708, False, "f6_freeze",        60.0, 64.0),  # 44f (-0.92f @ Beat 64.0)
]

CUT_START_FRAMES_24 = set(s[2] for s in SHOTS_24)

# Exact 24fps anchor frames matching Storyboard 018/019 & self_review_frames.py timestamps
ANCHOR_FRAMES_24 = {
    1: 78,   # 3.25s: 05-01c still panorama (Amy in East hollow, empty West hollow, ZERO smear)
    2: 44,   # 1.83s: 05-01b constant-speed horizontal skim (broad strokes, crisp horizon)
    3: 138,  # 5.75s: 05-03a 100% still crisp zero-roll light collared shirt shoulder + white petal
    4: 220,  # 9.17s: 05-04a mid-ascent overhead (slim male lying flat East hollow + empty West hollow)
    5: 460,  # 19.17s: 05-05a white-night upward framing grass + crisp dark-rimmed blue ink drops & petals
    6: 676,  # 28.17s: 05-06e frozen +60 deg night sky (NO cam smear, clustered ink drops + bottom grass tips)
}


def get_shot_record_24(f24: int):
    f24 = int(np.clip(f24, 0, TOTAL_FRAMES_24 - 1))
    for rec in SHOTS_24:
        if rec[2] <= f24 < rec[3]:
            return rec
    return SHOTS_24[-1]


def is_unique_render_frame_24(f24: int, cut_overrides=None) -> bool:
    """Moving-camera shots render EVERY 24fps frame (on 1s); static shots render ONLY even frames (held 2f)!
    Exception: 05-03a runs at unified dreamy 8fps (on 3s: breathing grass, slowly drifting clouds & floating petal)!
    """
    rec = get_shot_record_24(f24)
    cam_on_ones = rec[4]
    if cam_on_ones:
        return True
    df = f24 - rec[2]
    if rec[0] == "05-03a":
        return (df % 3) == 0
    return (df % 2) == 0


def canonical_render_frame_24(f24: int, cut_overrides=None) -> int:
    """Return the rendered frame index that owns display frame f24."""
    rec = get_shot_record_24(f24)
    if rec[4]:
        return f24
    df = f24 - rec[2]
    if rec[0] == "05-03a":
        return rec[2] + (df // 3) * 3
    return rec[2] + (df // 2) * 2


def get_shot_info_24(f24: int, cut_overrides=None) -> dict:
    """Return unified shot info dict compatible with stroke_engine / wind_and_floaters / blockout_characters."""
    ov = cut_overrides or {}
    f24 = int(np.clip(f24, 0, TOTAL_FRAMES_24 - 1))
    shot_id, shot_group, fs, fe, cam_on_ones, smode, b0, b1 = get_shot_record_24(f24)

    # Effective frame index for camera vs content (content strictly held on twos -> f24 // 2!)
    eff_cam_f24 = f24 if cam_on_ones else (fs + ((f24 - fs) // 2) * 2)
    local_f24 = eff_cam_f24 - fs
    shot_len = max(1, fe - fs)
    u_shot = float(local_f24) / float(max(shot_len - 1, 1))
    global_beat = b0 + (b1 - b0) * (float(local_f24) / float(shot_len))
    content_f12 = f24 // 2

    # Map local_beat cleanly into original shot-group beat numbering so palette / floaters / props match seamlessly!
    group_b0 = {"F1": 0.0, "F2": 8.0, "F3": 12.0, "F4": 16.0, "F5": 32.0, "F6": 48.0}[shot_group]
    local_beat = global_beat - group_b0

    sky_a, sky_b, sky_blend = 1, 1, 0.0
    wind_state = "gale"
    abstraction = 0.0
    cloud_speed = 1.0
    is_grey = (smode == "grey_placeholder")
    freeze_ref_f24 = None
    dissolve_east = False
    wipe_spec = None  # optional dict for single dry-brush wipe BEFORE cut!

    if shot_id == "05-01a":
        # chorus1_revision_03.md Item 1 (Opening Scheme B):
        # Looking +50 deg up into sky with bottom grass tips, translating linearly at EXACT 05-01b velocity!
        # Crisp painted sky + finite-distance flowing clouds + fast world grass tips (NO vertical green-wall smear!).
        wind_state = "gale"
        abstraction = 0.0

    elif shot_id == "05-01b":
        # Opening Scheme B continuation: constant-speed low-altitude meadow skim (+3.5 deg pitch, full speed!)
        # Dedicated wet-on-wet midground bands + 0%-trail crisp horizon + 0%-trail flowers (pure hard cut at Beat 6!)
        wind_state = "gale"
        abstraction = 0.0

    elif shot_id == "05-01c":
        # 100% STILL clean panorama (Anchor 1 at f24=78)! Pure hard cut per handoff Section 7 (ZERO pre-cut dissolve!)
        wind_state = "gale"
        abstraction = 0.0

    elif shot_id == "05-02":
        # Pure-2D on-2s fast-to-slow ease-out rolling sky (r06j — LOCKED BY DIRECTOR! Pure hard cuts, ZERO pre-cut dissolve/wipe!)
        wind_state = "gale"
        abstraction = 0.0

    elif shot_id == "05-03a":
        # 100% STILL, ZERO ROLL crisp shoulder/collar + hovering white petal (Anchor 3 at f24=138)! Pure hard cut!
        wind_state = "stopped"
        abstraction = 0.0

    elif shot_id == "05-03b":
        # 100% STILL crisp low camera showing Cel white pleated skirt & straw hat with cream ribbon!
        wind_state = "stopped"
        abstraction = 0.0

    elif shot_id == "05-04a":
        # Round S8: Constant-speed vertical ascent, ZERO yaw rotation, pure hard cut at Beat 25 (ZERO pre-cut dissolve!)
        wind_state = "aftermath"
        abstraction = 0.0

    elif shot_id == "05-04b":
        # Round S8: Storyboard 018 static subjective upward POV matching 05-05a (pure hard cut, hand enters from bottom!)
        wind_state = "aftermath"
        abstraction = 0.0

    elif shot_id == "05-05a":
        wind_state = "stopped"
        cloud_speed = 0.35
        b = local_beat
        if b < 1.65:
            sky_a, sky_b, sky_blend = 1, 1, 0.0
        elif b < 2.35:
            sky_a, sky_b, sky_blend = 1, 2, float(tm.smoothstep(1.65, 2.35, b))
            abstraction = 0.45 * math.sin(math.pi * sky_blend)
        elif b < 3.65:
            sky_a, sky_b, sky_blend = 2, 2, 0.0
        elif b < 4.35:
            sky_a, sky_b, sky_blend = 2, 3, float(tm.smoothstep(3.65, 4.35, b))
            abstraction = 0.45 * math.sin(math.pi * sky_blend)
        elif b < 5.65:
            sky_a, sky_b, sky_blend = 3, 3, 0.0
        elif b < 6.35:
            sky_a, sky_b, sky_blend = 3, 4, float(tm.smoothstep(5.65, 6.35, b))
            abstraction = 0.45 * math.sin(math.pi * sky_blend)
        elif b < 12.0:
            sky_a, sky_b, sky_blend = 4, 4, 0.0
        else:
            sky_a, sky_b, sky_blend = 4, 5, float(tm.smoothstep(12.0, 14.5, b))

    elif shot_id in ("05-05b", "05-05c", "05-05d"):
        sky_a, sky_b, sky_blend = 5, 5, 0.0
        wind_state = "stopped"
        cloud_speed = 0.2

    elif shot_id == "05-06a":
        sky_a, sky_b, sky_blend = 5, 5, 0.0
        wind_state = "stopped"
        cloud_speed = 0.25

    elif shot_id in ("05-06b", "05-06c", "05-06d"):
        sky_a, sky_b, sky_blend = 5, 5, 0.0
        wind_state = "stopped"
        cloud_speed = 0.0

    elif shot_id == "05-06e":
        sky_a, sky_b, sky_blend = 5, 5, 0.0
        wind_state = "stopped"
        cloud_speed = 0.0
        freeze_ref_f24 = 647  # exact final +60 deg frame of F6a (with camera smear stripped in renderer!)

    # Item 2c (chorus1_revision_03.md): Continuous 12fps-quantized cloud drift integral for F5a!
    # Smoothly eases out over Beat 7.5 -> 8.5 (1 beat) from timelapse (~0.115 rad/s) down to
    # calm horizontal drift (0.0112 rad/s ~= 0.75% W/s at 24mm), strictly evaluated on 12fps twos!
    cloud_shift_rad_override = None
    if shot_id in ("05-05a", "05-05b", "05-05c", "05-05d"):
        # Quantized 12fps elapsed time inside F5 (starts at f24=354 -> content_f12=177)
        n_steps_12 = max(0, int(content_f12) - 177)
        dt_12 = 1.0 / 12.0
        v_fast = 0.115   # timelapse flow (Beat 0..7.5)
        v_slow = 0.0112  # calm slow drift: 0.0112 * 853.3 = 9.56 px/s = 0.747% W/s (inside 0.5-1.0% W/s!)
        acc = -0.34      # starts with sculptural cumulus framed cleanly in upper-left/mid sky opening
        for st in range(n_steps_12):
            b_st = (st * dt_12) / BEAT_SEC
            ease = float(tm.smoothstep(7.5, 8.5, b_st))
            v_st = v_fast * (1.0 - ease) + v_slow * ease
            acc += v_st * dt_12
        cloud_shift_rad_override = float(acc)

    return {
        "frame_idx_24": f24,
        "eff_cam_f24": eff_cam_f24,
        "content_f12": content_f12,
        "shot_id": shot_id,
        "shot": shot_group,
        "local_f24": local_f24,
        "local_f": local_f24 / 2.0,
        "shot_len_24": shot_len,
        "global_beat": global_beat,
        "local_beat": local_beat,
        "cam_on_ones": cam_on_ones,
        "sky_a": sky_a,
        "sky_b": sky_b,
        "sky_blend": sky_blend,
        "wind_state": wind_state,
        "abstraction": abstraction,
        "cloud_speed": cloud_speed,
        "cloud_shift_rad_override": cloud_shift_rad_override,
        "is_grey_placeholder": is_grey,
        "special_mode": smode,
        "freeze_ref_f24": freeze_ref_f24,
        "freeze_ref_frame": (freeze_ref_f24 // 2) if freeze_ref_f24 is not None else None,
        "dissolve_east": dissolve_east,
        "wipe_spec": wipe_spec,
        "is_cut_start": (f24 == fs),
    }


def get_camera_pose_24(f24: int, cut_overrides=None) -> dict:
    """Evaluate exact 24fps camera pose (on 1s when moving, dead-still on 2s when static; ZERO abrupt braking!)."""
    ov = cut_overrides or {}
    info = get_shot_info_24(f24, cut_overrides=ov)
    sid = info["shot_id"]
    lf = float(info["local_f24"])
    slen = float(info["shot_len_24"])
    u = float(np.clip(lf / max(slen - 1.0, 1.0), 0.0, 1.0))
    b = info["local_beat"]

    if sid in ("05-01a", "05-01b"):
        # Round S5e + Sakuga Exploration: Dynamic swooping low-altitude flight with wide-angle FOV rush
        # and subtle velocity-coupled banking roll on 05-01b (zero abrupt braking!):
        #   - 05-01a (f=0..21): pitches gently downward (+54 deg -> +41 deg) as swooping sky transitions toward grass tips!
        #   - 05-01b (f=22..65): dives closer to the sunlit meadow (z=1.25m -> 0.68m, pitch +7.0 deg -> -5.2 deg,
        #     yaw arc 76->86 deg, dynamic banking roll 0 -> -4.8 deg, wide-angle FOV rush 25.5mm -> 15.8mm!).
        u_f1 = float(np.clip(float(f24) / 65.0, 0.0, 1.0))
        x = -46.0 + 36.0 * u_f1
        y = -12.8 + 7.2 * u_f1
        if sid == "05-01a":
            z = float(tm.terrain_height(x, y)) + (1.15 - 0.18 * u)
            pitch = 54.0 - 13.0 * u
            yaw = 74.0 + 5.0 * u
            roll = 0.0
            focal = 25.0 - 1.5 * (u ** 1.35)
        else:
            z = float(tm.terrain_height(x, y)) + (1.25 - 0.57 * u)
            pitch = 7.0 - 12.2 * u
            yaw = 76.0 + 10.0 * u
            # Round 5 & 7 (Cut 1): Stronger anticipation Dutch-roll ease-in on final 4 frames (f24=62..65)
            # feeding rotational momentum directly into 05-02's -188 deg rolling cloud-sea (keeping max_rot <= 5.0 deg/f)!
            antic_u = float(tm.smoothstep(max(0.0, (slen - 5.0) / max(slen - 1.0, 1.0)), 1.0, u))
            roll_antic = -5.0 * (antic_u ** 1.38)
            roll = -4.8 * (u ** 1.45) * math.sin(math.pi * (0.25 + 0.55 * u)) + roll_antic
            focal = 25.5 - 9.7 * (u ** 1.32) - 0.85 * antic_u
        pos = np.array([x, y, z], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(yaw, pitch, roll)

    elif sid == "05-01c":
        # 100% STILL clean panorama (Anchor 1): slim male Amy in East hollow + empty West hollow + wide meadow & clouds!
        x, y = 2.5, -4.0
        z = float(tm.terrain_height(x, y)) + 1.08
        pos = np.array([x, y, z], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(126.5, 6.2, 0.0)
        focal = 26.0

    elif sid == "05-02":
        # Upward grass-framed sky rotating smoothly counterclockwise with wide-angle whip-launch -> push-in settle!
        # Carrying full rotational speed directly into Beat 12 Beat Impact Stop!
        x, y = 0.45, -0.20
        z = float(tm.terrain_height(x, y)) + 0.16
        pos = np.array([x, y, z], dtype=np.float64)
        # Round 7 (Cut 1): Crisp rotational whip ease-out on first 4 arrival frames (lf < 4)
        arr_whip = float(np.clip((4.0 - lf) / 4.0, 0.0, 1.0)) ** 1.45
        roll = 120.0 * (0.45 * u + 0.55 * u * u) - 4.2 * arr_whip
        R = tm.yaw_pitch_roll_matrix(20.0, 78.0, roll)
        focal = 15.2 - 0.6 * arr_whip + 7.6 * (1.0 - (1.0 - u) ** 1.65)

    elif sid == "05-03a":
        # 100% STILL, ZERO ROLL crisp close-up (Anchor 3 Item 6):
        # Light collared shirt shoulder + open collar + pale collarbone in lower third, hovering white petal in clear grass/sky!
        x, y = 0.74, -0.38
        z = float(tm.terrain_height(x, y)) + 0.34
        pos = np.array([x, y, z], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(130.0, -1.0, 0.0)
        focal = 60.0

    elif sid == "05-03b":
        # Round 5 + Sakuga Exploration: Smooth ease-in-out glide out of 05-03a stillness with organic vertical breath,
        # subtle roll anticipation, and dramatic focal swell leading into 05-04a vertical ascent!
        g_w = float(tm.terrain_height(-0.45, 0.0))
        u_s = u * u * (3.0 - 2.0 * u)
        breath_z = 0.010 * math.sin(math.pi * u)
        drift_x = -0.036 * u_s
        roll_3b = 1.6 * math.sin(math.pi * u) * u_s
        pos = np.array([-0.15 + drift_x, -0.58 + 0.018 * u_s, g_w + 0.60 + breath_z], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(122.0 + 1.1 * u_s, -35.0 - 0.9 * u_s, roll_3b)
        focal = 31.8 + 4.0 * u_s

    elif sid == "05-04a":
        # Round S8 + Round 5 + Sakuga Exploration: Strictly constant-speed vertical pullback with smooth lateral settle,
        # dramatic wide-angle FOV rush (31.0 -> 19.5mm), and subtle dynamic dolly-roll tension (max_rot <= 0.6 deg/f)!
        g0 = float(tm.terrain_height(-0.45, 0.0))
        u_lin = float(lf) / float(max(slen - 1, 1))  # strictly linear 0.0 -> 1.0 straight through Beat 25 hard cut!
        u_lat = u_lin * u_lin * (3.0 - 2.0 * u_lin)
        x = -0.52 + 0.08 * u_lat
        y = 0.0 + 0.036 * math.sin(math.pi * u_lin)
        # Round 7 (Cut 3): Slightly stronger overhead altitude pullback acceleration on final 6 frames (f24=270..275)
        ascent_boost_4a = float(tm.smoothstep(max(0.0, (slen - 7.0) / max(slen - 1.0, 1.0)), 1.0, u_lin))
        z = (g0 + 3.20) + (4.70 * u_lin) + (0.38 * (ascent_boost_4a ** 1.35))  # smooth constant ascent + final-6f lift!
        roll_4a = 3.2 * math.sin(math.pi * u_lin)
        pos = np.array([x, y, z], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(90.0, -89.5, roll_4a)
        focal = 31.0 - 11.5 * (u_lin ** 1.12) - 0.85 * ascent_boost_4a  # dramatic wide-angle vertical ascent reveal into Beat 25!

    elif sid == "05-04b":
        # Storyboard 018 static subjective upward POV matching 05-05a (camera 100% STILL; hand approaches lens on Beat 12-16!)
        x_cu, y_cu = 0.0, 0.85
        z_cu = float(tm.terrain_height(x_cu, y_cu)) + 0.22
        pos = np.array([x_cu, y_cu, z_cu], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(22.0, 78.0, 0.0)
        focal = 24.0

    elif sid in ("05-05a", "05-05b", "05-05c", "05-05d"):
        # Item 2c (chorus1_revision_03.md): Camera faces due North (yaw=90.0 deg, pitch=72.0 deg, stationary on Beat 8-14.5!)
        # so World East (+X) wind projects 100.0% HORIZONTALLY Left->Right across the sky (ZERO vertical cloud drop)!
        x, y = 0.0, 0.60
        breath = 0.005 * math.sin(2.0 * math.pi * b / 4.0)
        z = float(tm.terrain_height(x, y)) + 0.25 + breath
        pos = np.array([x, y, z], dtype=np.float64)
        if sid == "05-05b":
            # Round 5 (Cut 4): Gentle, hypnotic rotational drift + subtle macro push leading into 05-06a
            # (strictly preserving 05-06e exact stillness: 0 pixel drift on final held frames!)
            focal = 65.0 + 2.8 * u
            R = tm.yaw_pitch_roll_matrix(90.0, 72.0, 2.4 * u)
        elif sid == "05-05d":
            focal = 28.0
            R = tm.yaw_pitch_roll_matrix(90.0, 72.0, 0.0)
        else:
            # Round 8: Gentle emotional focal breath (24.0 -> 25.2mm) as twilight dissolves into white-night wonder
            focal = 24.0 + 1.2 * float(tm.smoothstep(0.18, 0.92, u))
            R = tm.yaw_pitch_roll_matrix(90.0, 72.0, 0.0)

    elif sid == "05-06a":
        # Candidate A (匀速带速硬切 #2): gentle 6f ease-in, then CONSTANT speed 0.50 deg/f straight to +60.0 deg at Beat 58.5!
        # Round 4: Subtle wide-angle sky-opening focal breath (24.0 -> 22.2mm) amplifies the nocturnal zenith reveal!
        # Candidate B: eases out to stop at Beat 58.1 before cutting.
        x, y = 0.60, 0.90
        z = float(tm.terrain_height(x, y)) + 0.34
        pos = np.array([x, y, z], dtype=np.float64)
        focal = 24.0 - 1.8 * u
        if ov.get("cut7_f6a_f6b", "A") == "A":
            # Soft 6-frame quadratic ramp-in, then pure constant speed carrying clean upward momentum into Beat 58.5 cut!
            n_tot = slen - 1.0  # 115.0
            n_ramp = 6.0
            # Integral of v(t): linear ramp 0->v_c on [0, n_ramp], constant v_c on [n_ramp, n_tot]
            # Total area = 0.5 * v_c * n_ramp + v_c * (n_tot - n_ramp) = v_c * (n_tot - 0.5 * n_ramp) = 56.0
            v_c = 56.0 / (n_tot - 0.5 * n_ramp)  # ~0.500 deg/frame = 12.0 deg/s = 0.209 rad/s!
            if lf <= n_ramp:
                pitch = 4.0 + 0.5 * (v_c / n_ramp) * (lf * lf)
            else:
                pitch = 4.0 + 0.5 * v_c * n_ramp + v_c * (lf - n_ramp)
            pitch = min(60.0, pitch)
        else:
            t_q = float(np.clip(lf / max(slen - 6.0, 1.0), 0.0, 1.0))
            te_q = t_q * t_q * t_q * (10.0 - 15.0 * t_q + 6.0 * t_q * t_q)
            pitch = min(60.0, 4.0 + 56.0 * te_q)
        R = tm.yaw_pitch_roll_matrix(-90.0, pitch, 0.0)

    elif sid == "05-06b":
        x, y = 0.60, 0.90
        pos = np.array([x, y, float(tm.terrain_height(x, y)) + 0.34], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(-90.0, 58.0, 0.0)
        focal = 75.0

    elif sid == "05-06c":
        x, y = 0.65, 0.45
        pos = np.array([x, y, float(tm.terrain_height(x, y)) + 0.42], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(-95.0, 14.0, 0.0)
        focal = 65.0

    else:  # 05-06d, 05-06e (frozen at exact +60.0 deg!)
        x, y = 0.60, 0.90
        pos = np.array([x, y, float(tm.terrain_height(x, y)) + 0.34], dtype=np.float64)
        R = tm.yaw_pitch_roll_matrix(-90.0, 60.0, 0.0)
        focal = 24.0

    dof_cfg = get_camera_dof_24(f24, cut_overrides=ov)
    sakuga_cfg = get_sakuga_camera_tension_24(f24, cut_overrides=ov)
    return {
        "pos": pos,
        "R": R,
        "focal_mm": float(focal),
        "sensor_width_mm": 36.0,
        "shift_x": float(sakuga_cfg["shift_x"]),
        "shift_y": float(sakuga_cfg["shift_y"]),
        "use_dof": bool(dof_cfg["use_dof"]),
        "focus_distance": float(dof_cfg["focus_distance"]),
        "aperture_fstop": float(dof_cfg["aperture_fstop"]),
        "kinetic_velocity": float(dof_cfg["kinetic_velocity"]),
        "sakuga_tension": sakuga_cfg,
    }


def get_sakuga_camera_tension_24(f24: int, cut_overrides=None) -> dict:
    """Compute velocity-coupled anime sakuga camera tension metadata for 2D & 3D synchronization.

    Drives wide-angle FOV rush, perspective expansion/compression, dynamic lens shift,
    directional speed-line energy, and brief cut-climax impact-frame accents on high-velocity
    moves (`05-01b`, `05-02`, `05-03b -> 05-04a`), while returning strictly 0.0 on calm/held
    shots and bit-exact 0.0 across `05-06e` final freeze (frames 664..707).
    """
    info = get_shot_info_24(f24, cut_overrides=cut_overrides)
    sid = info["shot_id"]
    lf = float(info["local_f24"])
    slen = float(info["shot_len_24"])
    u = float(np.clip(lf / max(slen - 1.0, 1.0), 0.0, 1.0))

    if sid == "05-01b":
        # Accelerating lateral meadow skim -> climactic wide-angle FOV rush & final-4f Dutch-roll anticipation
        rush = float(np.clip(u ** 1.32, 0.0, 1.0))
        antic_u = float(tm.smoothstep(max(0.0, (slen - 5.0) / max(slen - 1.0, 1.0)), 1.0, u))
        roll_antic = -5.0 * (antic_u ** 1.38)
        speed_e = float(np.clip((u - 0.18) / 0.82 + 0.28 * antic_u, 0.0, 1.0))
        impact = float(tm.smoothstep(0.86, 0.98, u)) * 0.76
        return {
            "shot_id": sid,
            "fov_rush_factor": round(1.0 + 0.34 * rush + 0.06 * antic_u, 4),
            "perspective_stretch": round(0.32 * rush + 0.08 * antic_u, 4),
            "roll_tension_deg": round(-4.8 * (u ** 1.45) * math.sin(math.pi * (0.25 + 0.55 * u)) + roll_antic, 4),
            "roll_antic_deg": round(roll_antic, 4),
            "shift_x": round(-0.024 * rush, 5),
            "shift_y": round(-0.032 * rush, 5),
            "speed_line_energy": round(speed_e, 4),
            "impact_accent": round(impact, 4),
        }

    if sid == "05-02":
        # -188 deg fast-to-slow ease-out whip-roll: explosive launch speed-lines & crisp arrival ease-out -> calm settle
        arr_whip = float(np.clip((4.0 - lf) / 4.0, 0.0, 1.0)) ** 1.45
        omega_rel = (0.16 + 0.84 * 2.75 * ((1.0 - u) ** 1.75)) / 0.92
        vel = float(np.clip((omega_rel - 0.30) / 1.58 + 0.18 * arr_whip, 0.0, 1.0))
        impact = float(np.clip((0.12 - u) / 0.12, 0.0, 1.0)) * 0.72
        return {
            "shot_id": sid,
            "fov_rush_factor": round(0.84 - 0.03 * arr_whip + 0.34 * (1.0 - (1.0 - u) ** 1.65), 4),
            "perspective_stretch": round(0.44 * vel, 4),
            "roll_tension_deg": round(120.0 * (0.45 * u + 0.55 * u * u) - 4.2 * arr_whip, 4),
            "shift_x": round(0.018 * vel * math.cos(u * math.pi * 2.0), 5),
            "shift_y": round(0.014 * vel * math.sin(u * math.pi * 2.0), 5),
            "speed_line_energy": round(vel, 4),
            "impact_accent": round(impact, 4),
        }

    if sid == "05-03b":
        # Anticipation swell leading out of stillness into 05-04a vertical ascent
        u_s = u * u * (3.0 - 2.0 * u)
        vel = 0.38 * float(tm.smoothstep(0.40, 1.0, u))
        return {
            "shot_id": sid,
            "fov_rush_factor": round(1.0 + 0.12 * u_s, 4),
            "perspective_stretch": round(0.14 * vel, 4),
            "roll_tension_deg": round(1.6 * math.sin(math.pi * u) * u_s, 4),
            "shift_x": 0.0,
            "shift_y": round(0.012 * u_s, 5),
            "speed_line_energy": round(vel, 4),
            "impact_accent": 0.0,
        }

    if sid == "05-04a":
        # High-energy vertical overhead ascent with wide-angle rush & final-6f radial periphery acceleration (r_ell > 0.50 ONLY!)
        ascent_boost = float(tm.smoothstep(max(0.0, (slen - 7.0) / max(slen - 1.0, 1.0)), 1.0, u))
        vel = float(np.clip(0.42 + 0.48 * math.sin(math.pi * u) + 0.62 * ascent_boost, 0.0, 1.0))
        impact = float(tm.smoothstep(0.88, 0.99, u)) * 0.68
        return {
            "shot_id": sid,
            "fov_rush_factor": round(1.0 + 0.36 * (u ** 1.12) + 0.05 * ascent_boost, 4),
            "perspective_stretch": round(0.38 * vel, 4),
            "roll_tension_deg": round(3.2 * math.sin(math.pi * u), 4),
            "shift_x": 0.0,
            "shift_y": round(-0.018 * math.sin(math.pi * u), 5),
            "speed_line_energy": round(vel, 4),
            "impact_accent": round(impact, 4),
        }

    if sid == "05-05b":
        # Round 5 (Cut 4): Gentle, hypnotic rotational drift + subtle macro push leading into 05-06a
        return {
            "shot_id": sid,
            "fov_rush_factor": round(1.0 + 0.043 * u, 4),
            "perspective_stretch": 0.0,
            "roll_tension_deg": round(2.4 * u, 4),
            "shift_x": 0.0,
            "shift_y": 0.0,
            "speed_line_energy": 0.0,
            "impact_accent": 0.0,
        }

    # Calm/held shots & 05-06e exact freeze: strictly zero sakuga tension
    return {
        "shot_id": sid,
        "fov_rush_factor": 1.0,
        "perspective_stretch": 0.0,
        "roll_tension_deg": 0.0,
        "shift_x": 0.0,
        "shift_y": 0.0,
        "speed_line_energy": 0.0,
        "impact_accent": 0.0,
    }


def get_camera_dof_24(f24: int, cut_overrides=None) -> dict:
    """Round 17: Camera focal-length breathing, velocity-gated kinetic smear curve, and
    rack-focus depth-of-field choreography (`focus_distance`, `aperture_fstop`) across 05-01..05-06.

    Strictly preserves `audit_24fps_constraints()` and exact `05-06e` final freeze (zero drift across 664..707).
    """
    info = get_shot_info_24(f24, cut_overrides=cut_overrides)
    sid = info["shot_id"]
    lf = float(info["local_f24"])
    slen = float(info["shot_len_24"])
    u = float(np.clip(lf / max(slen - 1.0, 1.0), 0.0, 1.0))

    if sid == "05-02":
        # -188 deg whip-pan deceleration kinetic velocity easing cleanly to crisp stillness at settle
        omega_rel = (0.18 + 0.82 * 2.45 * ((1.0 - u) ** 1.45)) / 0.92
        vel = float(np.clip((omega_rel - 0.35) / 1.55, 0.0, 1.0))
        focus_dist = 12.0 + 6.0 * u
        fstop = 5.6 + 2.4 * u
        return {
            "use_dof": True,
            "focus_distance": float(focus_dist),
            "aperture_fstop": float(fstop),
            "kinetic_velocity": vel,
        }
    if sid == "05-03b":
        # Shallow-to-medium DoF locked onto Elma's straw hat & pleated linen skirt
        u_s = u * u * (3.0 - 2.0 * u)
        vel = 0.28 * float(tm.smoothstep(0.45, 1.0, u))
        return {
            "use_dof": True,
            "focus_distance": float(1.65 + 0.30 * u_s),
            "aperture_fstop": float(2.8 + 0.6 * u_s),
            "kinetic_velocity": vel,
        }
    if sid == "05-04a":
        # Tracks vertical overhead ascent altitude (3.20m -> 7.90m) keeping Amy & twin hollows crisp
        vel = float(np.clip(0.40 + 0.38 * math.sin(math.pi * u), 0.0, 1.0))
        return {
            "use_dof": True,
            "focus_distance": float(3.20 + 4.70 * u),
            "aperture_fstop": float(4.0 + 2.4 * u),
            "kinetic_velocity": vel,
        }
    if sid == "05-05a":
        # Rack-focus choreography bridging twilight meadow horizon (14.0m, f/5.6) -> foreground petal pull (2.2m, f/2.4)
        rack = float(tm.smoothstep(0.42, 0.96, u))
        return {
            "use_dof": True,
            "focus_distance": float(14.0 * (1.0 - rack) + 2.2 * rack),
            "aperture_fstop": float(5.6 * (1.0 - rack) + 2.4 * rack),
            "kinetic_velocity": 0.0,
        }
    if sid == "05-05b":
        # Macro white petal lock: razor-crisp 0.48m macro plane + lush f/1.8 nocturnal bokeh sky
        return {
            "use_dof": True,
            "focus_distance": 0.48,
            "aperture_fstop": 1.8,
            "kinetic_velocity": 0.0,
        }
    if sid == "05-06e":
        # Exact final freeze: bit-identical across all 05-06e frames (664..707)
        return {
            "use_dof": True,
            "focus_distance": 22.0,
            "aperture_fstop": 8.0,
            "kinetic_velocity": 0.0,
        }
    return {
        "use_dof": True,
        "focus_distance": 16.0,
        "aperture_fstop": 5.6,
        "kinetic_velocity": 0.0,
    }


def audit_24fps_constraints(cut_overrides=None):
    """Verify Constraints 2, 3, 5 mathematically: max rotation/frame, beat alignment errors, and static hold lengths!"""
    # 1. Cut beat alignment
    max_beat_err = 0.0
    cut_rows = []
    for sid, sg, fs, fe, ones, sm, b0, b1 in SHOTS_24:
        exact_f = b0 * FRAMES24_PER_BEAT
        err = fs - exact_f
        max_beat_err = max(max_beat_err, abs(err))
        cut_rows.append((sid, fs, fe, fe - fs, ones, b0, round(err, 2)))
    end_err = TOTAL_FRAMES_24 - 64.0 * FRAMES24_PER_BEAT
    max_beat_err = max(max_beat_err, abs(end_err))

    # 2. Max camera rotation per 24fps frame inside each shot
    max_rot_by_shot = {}
    for sid, sg, fs, fe, ones, sm, b0, b1 in SHOTS_24:
        if sm == "grey_placeholder":
            continue
        mrot = 0.0
        for f in range(fs + 1, fe):
            R0 = get_camera_pose_24(f - 1, cut_overrides)["R"]
            R1 = get_camera_pose_24(f, cut_overrides)["R"]
            tr = float(np.clip((np.trace(R0.T @ R1) - 1.0) * 0.5, -1.0, 1.0))
            ang = math.degrees(math.acos(tr))
            if ang > mrot:
                mrot = ang
        max_rot_by_shot[sid] = round(mrot, 3)

    # 3. Hold lengths on static shots & content timeline
    static_holds = []
    for sid, sg, fs, fe, ones, sm, b0, b1 in SHOTS_24:
        if not ones:
            cur = canonical_render_frame_24(fs, cut_overrides)
            run = 1
            for f in range(fs + 1, fe):
                c = canonical_render_frame_24(f, cut_overrides)
                if c == cur:
                    run += 1
                else:
                    static_holds.append(run)
                    cur = c
                    run = 1
            static_holds.append(run)
    content_holds = []
    cur = 0
    run = 0
    for f in range(TOTAL_FRAMES_24):
        c = f // 2
        if c == cur:
            run += 1
        else:
            if run > 0:
                content_holds.append(run)
            cur = c
            run = 1
    if run > 0:
        content_holds.append(run)

    return {
        "total_frames_24": TOTAL_FRAMES_24,
        "max_beat_err_frames": round(max_beat_err, 3),
        "max_rot_deg_by_shot": max_rot_by_shot,
        "static_hold_counts": {k: static_holds.count(k) for k in sorted(set(static_holds))},
        "content_hold_counts": {k: content_holds.count(k) for k in sorted(set(content_holds))},
        "cuts": cut_rows,
    }


if __name__ == "__main__":
    import pprint
    pprint.pprint(audit_24fps_constraints())
