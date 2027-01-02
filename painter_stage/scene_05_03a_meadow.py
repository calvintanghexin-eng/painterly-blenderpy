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
import os
import sys
import numpy as np
import palette as pal

_BLENDER_STAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_stage")
if _BLENDER_STAGE_DIR not in sys.path:
    sys.path.insert(0, _BLENDER_STAGE_DIR)
import terrain_math as tm


_PAINTERLY_CACHE = {}

# Round 27 + 51 + 58 + Round 73 Botanical Painterly Gouache Grass Palette (richer sunlit olive-ochre, warm sienna-olive, golden-sage & deep olive-moss folds — ZERO neon green, ZERO dark outlines)
_C_WHEAT_TIP_HI      = np.array([0.936, 0.890, 0.582], dtype=np.float32)  # #EFE394 backlit wheat-gold seed/blade tip glint
_C_WHEAT_GOLD_GLINT  = np.array([0.904, 0.844, 0.492], dtype=np.float32)  # #E7D77D sunlit wheat-gold crest glint
_C_SUN_EDGE          = np.array([0.878, 0.818, 0.478], dtype=np.float32)  # #E0D17A warm pale golden-ochre rim
_C_SUN_HI            = np.array([0.850, 0.786, 0.446], dtype=np.float32)  # #D9C872 Round 107 airy sun-bleached wheat-ochre upper face
_C_HILL_GOLD_HI      = np.array([0.828, 0.768, 0.402], dtype=np.float32)  # #D3C466 Round 107 sunlit wheat-ochre hill crest
_C_HILL_GOLD_LO      = np.array([0.724, 0.682, 0.324], dtype=np.float32)  # #B9AE53 Round 107 warm sage-ochre mid-crest
_C_GOLDEN_SAGE       = np.array([0.638, 0.658, 0.304], dtype=np.float32)  # #A3A84D Round 107 airy sage-olive meadow tapestry
_C_SUN_LO            = np.array([0.778, 0.708, 0.348], dtype=np.float32)  # #C6B559 Round 107 sun-bleached wheat-ochre plane
_C_CREST_STRAW       = np.array([0.836, 0.768, 0.422], dtype=np.float32)  # #D5C46C warm sunlit wheat-ochre crest dab
_C_CREST_OCHRE       = np.array([0.752, 0.672, 0.316], dtype=np.float32)  # #C0AB51 warm sienna-ochre meadow highlight dab
_C_OCHRE_MID         = np.array([0.720, 0.634, 0.292], dtype=np.float32)  # #B8A24A warm sienna-olive meadow tapestry
_C_SAGE_HI           = np.array([0.494, 0.544, 0.222], dtype=np.float32)  # #7E8B39 Round 107 airy sage-olive midtone
_C_MEADOW_FRESH      = np.array([0.412, 0.548, 0.196], dtype=np.float32)  # #698C32 rich sunlit olive-green flat-brush contrast
_C_MEADOW_GREEN      = np.array([0.336, 0.456, 0.172], dtype=np.float32)  # #56742C deep sienna-olive meadow midtone
_C_CRADLE_MOSS_MID   = np.array([0.298, 0.362, 0.158], dtype=np.float32)  # #4C5C28 velvety olive-moss cradle transition
_C_SAGE_LO           = np.array([0.282, 0.352, 0.156], dtype=np.float32)  # #485A28 rich deep olive-moss underside fold
_C_CRADLE_MOSS_DEEP  = np.array([0.224, 0.282, 0.122], dtype=np.float32)  # #39481F velvety deep olive-moss cradle pocket
_C_MOSS_MID          = np.array([0.208, 0.274, 0.114], dtype=np.float32)  # #35461D deep olive-moss underside fold
_C_MOSS_DEEP         = np.array([0.152, 0.206, 0.088], dtype=np.float32)  # #273416 dark-olive nest shadow


def _draw_cantilever_ribbon_blade(
    canvas: np.ndarray,
    pose: dict,
    c_root: np.ndarray,
    c_under: np.ndarray,
    c_mid: np.ndarray,
    c_sun: np.ndarray,
    c_edge: np.ndarray,
    alpha: float = 0.92,
    blade_seed: float = 0.0,
    sun_boost: float = 0.55,
    edge_strength: float = 0.35,
    haze_k: float = 0.0,
    sky_hor: np.ndarray = None,
    face_excl_mask: np.ndarray = None,
    plane_bias: float = 0.0,
):
    """Round 26: Textured hog-bristle flat-brush gouache grass stroke rasterizer (ZERO vector outlines!).

    Replaces Round 23-25's crisp dark-outlined + center-striped vector ribbon with authentic painted
    hog-bristle gouache brushwork:
      - Multi-bristle longitudinal tracks with dry-brush ink depletion & broken painterly lift-off at tips
      - Soft organic feathered dry-brush edges (ZERO razor-sharp dark outline border!)
      - Cohesive flat-brush gouache value planes (warm golden-straw sunlit planes vs. shaded olive-moss
        planes) with subtle organic pigment variation along the stroke (ZERO artificial bright center stripe!)
      - 100% blade-space locked bristle & paper-tooth texture -> zero boiling across on-2s wind poses!
    """
    H, W, _ = canvas.shape
    pts = pose["points"]
    hws = pose["half_widths"]
    n_seg = pts.shape[0] - 1
    if n_seg < 1:
        return

    max_hw = float(np.max(hws))
    pad = max(3, int(math.ceil(max_hw + 3.0)))
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad)
    x1 = min(W, int(math.ceil(float(np.max(pts[:, 0])))) + pad + 1)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad)
    y1 = min(H, int(math.ceil(float(np.max(pts[:, 1])))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    bh = y1 - y0
    bw = x1 - x0
    gx = np.arange(x0, x1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1, dtype=np.float32)[:, None]

    # Consistent per-blade sunward normal orientation (+lat points away from upper-left sun)
    chord_x = float(pts[-1, 0] - pts[0, 0])
    chord_y = float(pts[-1, 1] - pts[0, 1])
    c_len = math.hypot(chord_x, chord_y) + 1e-6
    cnx = -chord_y / c_len
    cny = chord_x / c_len
    n_sign = 1.0 if (cnx * 0.7071 + cny * 0.7071) >= 0.0 else -1.0

    best_norm = np.full((bh, bw), 1e6, dtype=np.float32)
    best_deuc = np.full((bh, bw), 1e6, dtype=np.float32)
    best_hw = np.full((bh, bw), 1.0, dtype=np.float32)
    best_s = np.zeros((bh, bw), dtype=np.float32)
    best_lat = np.zeros((bh, bw), dtype=np.float32)

    inv_n = 1.0 / float(n_seg)
    for i in range(n_seg):
        p0x = float(pts[i, 0])
        p0y = float(pts[i, 1])
        vx = float(pts[i + 1, 0]) - p0x
        vy = float(pts[i + 1, 1]) - p0y
        seg_l2 = vx * vx + vy * vy
        if seg_l2 < 1e-6:
            continue
        seg_l = math.sqrt(seg_l2)
        inv_l = 1.0 / seg_l
        tx = vx * inv_l
        ty = vy * inv_l
        nx = (-ty) * n_sign
        ny = tx * n_sign

        dx = gx - p0x
        dy = gy - p0y
        u = np.clip((dx * tx + dy * ty) * inv_l, 0.0, 1.0)
        qx = dx - u * vx
        qy = dy - u * vy
        d_euc = np.hypot(qx, qy)
        hw_i = float(hws[i])
        hw_loc = hw_i + u * (float(hws[i + 1]) - hw_i)
        d_norm = d_euc / np.maximum(hw_loc, 0.40)

        better = d_norm < best_norm
        if np.any(better):
            best_norm = np.where(better, d_norm, best_norm)
            best_deuc = np.where(better, d_euc, best_deuc)
            best_hw = np.where(better, hw_loc, best_hw)
            s_loc = (float(i) + u) * inv_n
            best_s = np.where(better, s_loc, best_s)
            lat_s = (dx * nx + dy * ny) / np.maximum(hw_loc, 0.45)
            best_lat = np.where(better, lat_s, best_lat)

    # Organic hog-bristle silhouette modulation (soft dry-brush ragged edge, ZERO razor-sharp vector border)
    seed_f = float(blade_seed)
    bristle_wob = (
        0.10 * np.sin(best_s * 11.5 + seed_f * 2.7)
        + 0.06 * np.cos(best_s * 23.0 - seed_f * 1.9)
    ).astype(np.float32)
    eff_hw = best_hw * (1.0 + bristle_wob)
    # Slightly softer gouache edge ramp (2.2px feather) so strokes paint INTO the meadow bed seamlessly
    edge_aa = np.clip((eff_hw + 0.85 - best_deuc) / 2.25, 0.0, 1.0)
    mask = edge_aa > 0.015
    if face_excl_mask is not None:
        mask = mask & (~face_excl_mask[y0:y1, x0:x1])
    if not np.any(mask):
        return

    s_m = best_s[mask]
    lat_m = np.clip(best_lat[mask], -1.0, 1.0)
    ea = edge_aa[mask]

    # 1) Blade-space locked hog-bristle tracks & dry-brush lift-off (zero boiling!)
    b_track = (
        0.52 * np.sin(lat_m * 11.4 + seed_f * 3.7 + 1.1 * s_m)
        + 0.30 * np.cos(lat_m * 19.2 - seed_f * 2.3 + 2.4 * s_m)
        + 0.18 * np.sin(lat_m * 31.0 + s_m * 7.0 + seed_f * 1.1)
    ).astype(np.float32)
    tooth_m = (
        0.55 * np.sin(s_m * 29.0 + lat_m * 5.2 + seed_f * 4.1)
        + 0.45 * np.cos(s_m * 47.0 - lat_m * 9.5 + seed_f * 1.7)
    ).astype(np.float32)
    # Dry-brush bristle separation near outer edges (|lat| > 0.62) and tip lift-off (s > 0.72)
    outer_dry = np.clip((np.abs(lat_m) - 0.58) / 0.42, 0.0, 1.0)
    tip_dry = np.clip((s_m - 0.68) / 0.32, 0.0, 1.0)
    dry_break = np.clip(1.0 - (0.30 * outer_dry + 0.34 * tip_dry) * np.clip(0.55 - 0.48 * b_track - 0.26 * tooth_m, 0.0, 1.0), 0.18, 1.0)
    # Soft gouache brush touch-down at base & textured dry-brush opacity
    ea = (ea * ea * (3.0 - 2.0 * ea) * dry_break * float(alpha)).astype(np.float32)

    # 2) Cohesive painterly flat-brush gouache plane shading (NO dark outline border, NO bright center stripe!)
    #    Each stroke reads as a unified loaded flat-brush plane (sunlit golden-straw, sage-olive, or deep moss)
    #    with a natural root-to-tip warmth transition and gentle cross-blade plane turn.
    t_root = np.clip(s_m / 0.36, 0.0, 1.0)[:, None]
    t_upper = np.clip((s_m - 0.18) / 0.68, 0.0, 1.0)[:, None]
    # Gentle soft cross-blade plane turn (never a harsh black-vs-yellow split!)
    soft_turn = np.clip(0.54 - 0.36 * lat_m + float(plane_bias), 0.0, 1.0)[:, None]
    base_col = c_root[None, :] * (1.0 - t_root) + c_mid[None, :] * t_root

    sun_w = np.clip((0.28 + 0.66 * t_upper) * float(sun_boost), 0.0, 0.94)
    lit_plane = base_col * (1.0 - sun_w) + c_sun[None, :] * sun_w
    # Shaded side stays warm olive-moss harmonized with base_col (never an artificial dark outline!)
    shd_w = (0.34 + 0.24 * (1.0 - t_upper))
    shd_plane = base_col * (1.0 - shd_w) + c_under[None, :] * shd_w
    col = shd_plane * (1.0 - soft_turn) + lit_plane * soft_turn

    # Subtle warm sunlit plane catch along upper sunward third (soft, painterly, never a hard stripe)
    if edge_strength > 0.01:
        warm_catch = (
            np.clip((-lat_m + 0.18) / 0.95, 0.0, 1.0)
            * np.clip((s_m - 0.22) / 0.55, 0.0, 1.0)
            * np.clip((1.05 - s_m) / 0.22, 0.0, 1.0)
            * (0.36 * float(edge_strength))
        )[:, None]
        col = col * (1.0 - warm_catch) + c_edge[None, :] * warm_catch

    # 3) Organic hog-bristle pigment ridge & warm-cool brush loading variation (locked to blade -> zero boiling!)
    ridge_mod = (0.048 * b_track + 0.028 * tooth_m)[:, None].astype(np.float32)
    # Subtle warm ochre vs olive pigment shift across bristles
    temp_vec = np.array([0.022, 0.014, -0.018], dtype=np.float32)[None, :]
    col = col * (1.0 + ridge_mod) + (b_track[:, None] * temp_vec)

    # 4) Subtle horizon atmospheric haze for distant hill-crest tier
    if haze_k > 0.004 and sky_hor is not None:
        hk = float(haze_k)
        col = col * (1.0 - hk) + (0.64 * _C_OCHRE_MID + 0.36 * sky_hor)[None, :] * hk

    col = np.clip(col, 0.04, 0.955).astype(np.float32)
    patch = canvas[y0:y1, x0:x1]
    patch[mask] = patch[mask] * (1.0 - ea[:, None]) + col * ea[:, None]


def _eval_kinked_side_leaf_pose(
    x_root: float,
    y_root: float,
    length: float,
    branch_angle_rad: float,
    knee_s: float,
    knee_fold_rad: float,
    width_base: float,
    t_sec: float,
    depth: float,
    blade_seed: float,
    x_span: float,
    gust_settle: float = 0.0,
    wind_amp: float = 0.22,
    n_segments: int = 8,
) -> dict:
    """Round 26: Botanical side-leaf pose with a natural knee/kink bend (realistic folded reed leaf!).

    Shoots out cleanly from a reed stalk at `branch_angle_rad` (crisp 25-55 deg V-angle), then
    naturally bends/kinks over around `s ~ knee_s` under gravity while swaying gently in the breeze.
    Preserves exact root anchoring (`dx(0)==0, dy(0)==0`) and exact arc-length.
    """
    n_seg = max(5, int(n_segments))
    L = max(1e-4, float(length))
    ds = L / float(n_seg)
    u_x = float(x_root) / max(float(x_span), 1e-4)
    seed_f = float(blade_seed)

    pts = np.empty((n_seg + 1, 2), dtype=np.float32)
    pts[0, 0] = float(x_root)
    pts[0, 1] = float(y_root)
    angles = np.empty(n_seg, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)

    # Broad flat-brush leaf belly tapering cleanly to a natural pointed tip
    hw_base = max(0.8, 0.5 * float(width_base))
    taper_root = 0.72 + 0.28 * np.clip(s_vals / 0.22, 0.0, 1.0)
    taper_tip = np.power(np.clip(1.0 - np.power(s_vals, 1.65), 0.0, 1.0), 0.78)
    half_widths = (hw_base * taper_root * taper_tip).astype(np.float32)

    cx, cy = float(x_root), float(y_root)
    ks = float(np.clip(knee_s, 0.25, 0.72))
    for i in range(n_seg):
        s_m = (float(i) + 0.5) / float(n_seg)
        # Smoothly localized botanical knee fold (sharp enough to look genuinely folded, smooth enough to be natural)
        knee_t = 1.0 / (1.0 + math.exp(-((s_m - ks) / 0.11)))
        theta_rest = float(branch_angle_rad) + float(knee_fold_rad) * (0.14 * s_m + 0.86 * knee_t)

        # Gentle breeze + subtle tip flutter coupled to travelling meadow wave
        t_eff = float(t_sec) - 0.16 * (s_m ** 1.15)
        ph1 = 4.20 * u_x + 2.40 * float(depth) - 5.40 * t_eff
        ph2 = 0.62 * 4.20 * u_x + 0.85 * 2.40 * float(depth) - 3.35 * t_eff + 0.85
        w_gust = 0.68 * math.sin(ph1) + 0.32 * math.sin(ph2)
        w_fl = 0.18 * (max(0.0, s_m - 0.55) / 0.45) ** 1.5 * math.sin(12.0 * t_eff + 2.3 * seed_f)
        d_theta = float(wind_amp) * (s_m ** 1.95) * (0.18 + 0.82 * w_gust + w_fl)
        if abs(float(gust_settle)) > 1e-5:
            d_theta += -0.28 * float(gust_settle) * (s_m ** 1.6)

        theta = theta_rest + d_theta
        angles[i] = theta
        cx += ds * math.cos(theta)
        cy += ds * math.sin(theta)
        pts[i + 1, 0] = cx
        pts[i + 1, 1] = cy

    diffs = np.diff(pts, axis=0)
    bent_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    return {
        "points": pts,
        "angles": angles,
        "s_vals": s_vals,
        "half_widths": half_widths,
        "rest_length": float(L),
        "bent_length": bent_len,
    }


def _build_branching_reed_stalks(W: int, H: int) -> list:
    """Round 27 + Round 77: Lush, tall sunlit golden-olive framing foreground grass clusters on BOTH the
    left third (`x ~ 0.00..0.34`, sweeping up into the sky to `y ~ 0.16..0.32`) and right edge (`x ~ 0.80..1.00`),
    framing Amy's reclining figure in an intimate nested grass hollow while keeping her sunlit face/cheek
    and rounded dark hair silhouette 100% clean.
    """
    s = float(H) / 720.0
    # Each stalk: (u_root, y_root_off, stalk_len, stalk_wid, lean_deg, droop_deg, stiff, depth, tone, seed, leaves)
    # Each leaf:  (s_attach, side_sign [-1 left / +1 right], v_angle_deg, leaf_len, leaf_wid, knee_s, knee_fold_deg, is_lit)
    return [
        # --- LEFT-THIRD TALL FRAMING FOREGROUND GRASS CLUSTER (x ~ 0.00..0.34, Round 99 raised framing) ---
        # Stalk 1: Tall graceful far-left branching reed arching high into the cerulean sky (y ~ 0.12)
        (0.026, 20.0 * s, 682.0 * s, 21.6 * s,  7.5,  18.0, 1.20, 0.96, 0.88, 101.3, [
            (0.28, +1, 34.0, 192.0 * s, 24.0 * s, 0.44,  48.0, True),
            (0.44, -1, 38.0, 164.0 * s, 22.0 * s, 0.48, -42.0, False),
            (0.60, +1, 30.0, 180.0 * s, 22.4 * s, 0.42,  52.0, True),
            (0.75, -1, 30.0, 148.0 * s, 20.0 * s, 0.50, -38.0, True),
            (0.87, +1, 26.0, 126.0 * s, 17.6 * s, 0.46,  40.0, True),
        ]),
        # Stalk 2: Tall inner-left branching reed breaking cleanly into the sky (y ~ 0.14)
        (0.102, 22.0 * s, 646.0 * s, 20.6 * s, -5.5, -12.0, 1.18, 0.94, 0.78, 107.9, [
            (0.28, -1, 36.0, 174.0 * s, 22.8 * s, 0.46, -46.0, False),
            (0.44, +1, 32.0, 194.0 * s, 23.8 * s, 0.42,  54.0, True),
            (0.60, -1, 28.0, 158.0 * s, 21.2 * s, 0.48, -40.0, False),
            (0.76, +1, 26.0, 148.0 * s, 19.8 * s, 0.44,  44.0, True),
            (0.89, -1, 26.0, 120.0 * s, 16.8 * s, 0.50, -32.0, True),
        ]),
        # Stalk 3: Tall sunlit golden-olive arching stalk at x ~ 0.176 rising high into sky (y ~ 0.19)
        (0.176, 20.0 * s, 598.0 * s, 19.8 * s,  9.5,  22.0, 1.14, 0.92, 0.92, 113.5, [
            (0.32, -1, 40.0, 166.0 * s, 22.0 * s, 0.45, -48.0, True),
            (0.50, +1, 34.0, 182.0 * s, 22.8 * s, 0.42,  54.0, True),
            (0.68, -1, 30.0, 146.0 * s, 19.8 * s, 0.48, -40.0, False),
            (0.84, +1, 26.0, 128.0 * s, 18.0 * s, 0.46,  42.0, True),
        ]),
        # Stalk 4: Rich olive-moss & golden-tipped stalk at x ~ 0.072 rising to y ~ 0.28 (lush depth!)
        (0.072, 18.0 * s, 520.0 * s, 19.0 * s, 15.0,  28.0, 1.12, 0.98, 0.60, 121.1, [
            (0.34, +1, 38.0, 166.0 * s, 22.6 * s, 0.44,  52.0, False),
            (0.53, -1, 42.0, 150.0 * s, 21.0 * s, 0.46, -46.0, False),
            (0.71, +1, 34.0, 134.0 * s, 19.4 * s, 0.44,  48.0, True),
            (0.86, -1, 30.0, 108.0 * s, 17.0 * s, 0.48, -36.0, True),
        ]),
        # Stalk 5: Tall sunlit golden-olive arching stalk at x ~ 0.244 sweeping into sky (y ~ 0.26)
        (0.244, 22.0 * s, 536.0 * s, 18.2 * s, -7.5, -18.0, 1.12, 0.91, 0.88, 129.7, [
            (0.36, -1, 42.0, 154.0 * s, 21.6 * s, 0.44, -50.0, True),
            (0.57, +1, 36.0, 158.0 * s, 20.8 * s, 0.46,  52.0, True),
            (0.77, -1, 30.0, 122.0 * s, 18.4 * s, 0.48, -42.0, True),
        ]),
    ]


def _build_round77_extra_framing_stalks(W: int, H: int) -> list:
    """Round 77 + Round 79: Additional outer-left-third (x ~ 0.308) and taller right-edge (x ~ 0.85..0.98)
    sunlit golden-olive framing grass plumes extending into upper-left (y ~ 0.16..0.38) and upper-right
    (y ~ 0.18..0.36) with broad curved gouache strokes, cradling Amy while keeping her face & hair clean.
    """
    s = float(H) / 720.0
    return [
        # Outer-left-third sunlit framing stalk at x ~ 0.308 sweeping gracefully to y ~ 0.28
        (0.308, 22.0 * s, 524.0 * s, 18.0 * s, -12.0, -24.0, 1.08, 0.90, 0.90, 137.3, [
            (0.38, -1, 38.0, 148.0 * s, 20.2 * s, 0.46, -44.0, True),
            (0.60, +1, 34.0, 138.0 * s, 18.8 * s, 0.44,  46.0, False),
            (0.80, -1, 28.0, 112.0 * s, 16.4 * s, 0.48, -36.0, True),
        ]),
        # Round 79: Tall upper-left sunlit golden-olive arching plume at x ~ 0.048 reaching y ~ 0.16
        (0.048, 20.0 * s, 642.0 * s, 20.4 * s,  11.0,  22.0, 1.18, 0.95, 0.92, 790.1, [
            (0.34, +1, 34.0, 174.0 * s, 22.4 * s, 0.44,  48.0, True),
            (0.56, -1, 32.0, 152.0 * s, 20.2 * s, 0.46, -40.0, True),
            (0.76, +1, 28.0, 134.0 * s, 18.2 * s, 0.44,  42.0, True),
        ]),
        # Right-edge tall golden-olive framing plume at x ~ 0.974 arching gracefully inward into upper-right (Round 99 raised!)
        (0.974, 20.0 * s, 558.0 * s, 21.0 * s, -11.0, -22.0, 1.16, 0.96, 0.88, 145.9, [
            (0.34, -1, 36.0, 168.0 * s, 22.0 * s, 0.45, -46.0, True),
            (0.54, +1, 34.0, 152.0 * s, 20.0 * s, 0.46,  42.0, False),
            (0.72, -1, 30.0, 134.0 * s, 18.6 * s, 0.44, -40.0, True),
            (0.80, -1, 26.0, 108.0 * s, 16.0 * s, 0.48, -32.0, True),
        ]),
        # Right-flank sunlit plume at x ~ 0.928 rising into upper-right (y ~ 0.25..0.29), clear of cloud top & hair core
        (0.928, 22.0 * s, 542.0 * s, 19.6 * s,  -6.5, -15.0, 1.14, 0.95, 0.92, 153.5, [
            (0.38, +1, 34.0, 152.0 * s, 20.4 * s, 0.46,  44.0, True),
            (0.58, -1, 32.0, 144.0 * s, 19.6 * s, 0.44, -42.0, True),
            (0.74, +1, 28.0, 118.0 * s, 17.4 * s, 0.48,  38.0, True),
        ]),
        # Inner right-edge sunlit framing plume at x ~ 0.872 arching outward/upward (y ~ 0.25..0.32)
        (0.872, 24.0 * s, 534.0 * s, 18.6 * s,  12.0,  24.0, 1.10, 0.93, 0.86, 161.1, [
            (0.42, +1, 36.0, 146.0 * s, 19.6 * s, 0.46,  46.0, True),
            (0.64, -1, 32.0, 130.0 * s, 18.2 * s, 0.44, -40.0, False),
            (0.82, +1, 28.0, 108.0 * s, 16.2 * s, 0.48,  34.0, True),
        ]),
    ]


def _draw_branching_reed_stalk(
    canvas: np.ndarray,
    stalk_spec: tuple,
    W: int,
    H: int,
    t_wind: float,
    gust_settle: float = 0.0,
    face_excl_mask: np.ndarray = None,
    alpha_scale: float = 1.0,
) -> dict:
    """Round 26: Render a sturdy botanical branching reed stalk with 3-5 alternating kinked flat-brush side leaves.

    Uses `eval_05_03a_cantilever_blade_pose` for root-anchored arc-length-preserving stalk sway and
    `_eval_kinked_side_leaf_pose` for each alternating V-angle branching leaf, painted with textured
    hog-bristle gouache planes (warm golden-straw `#D8C86E`/`#C4B252` sunlit planes + deep olive-moss
    `#52642C`/`#38481E` shaded planes, ZERO dark vector outlines).
    """
    (u_root, y_off, stalk_len, stalk_wid, lean_deg, droop_deg, stiff, depth, tone, seed, leaves) = stalk_spec
    x_root = u_root * float(W)
    y_root = float(H) + float(y_off)

    # Sturdy main stalk pose (gentler wind_amp so sturdy reed stalks sway naturally, never giant cartoon arcs!)
    stalk_pose = tm.eval_05_03a_cantilever_blade_pose(
        x_root=x_root, y_root=y_root, depth=depth, length=stalk_len,
        base_angle_rad=-0.5 * math.pi + math.radians(lean_deg),
        rest_droop_rad=math.radians(droop_deg),
        t_sec=t_wind, n_segments=9, stiffness=stiff,
        gust_settle=gust_settle, width_base=stalk_wid, blade_seed=seed,
        x_span=float(W), wind_amp=0.22, flat_brush_fullness=0.72,
    )
    pts = stalk_pose["points"]
    angs = stalk_pose["angles"]
    n_seg = len(angs)

    c_stalk_mid = _C_SAGE_LO * (1.0 - tone) + _C_OCHRE_MID * tone
    c_stalk_sun = _C_SUN_LO * (1.0 - 0.55 * tone) + _C_SUN_HI * (0.55 * tone)
    _draw_cantilever_ribbon_blade(
        canvas, stalk_pose,
        c_root=_C_MOSS_DEEP, c_under=_C_MOSS_MID, c_mid=c_stalk_mid,
        c_sun=c_stalk_sun, c_edge=_C_SUN_EDGE,
        alpha=0.94 * float(alpha_scale), blade_seed=seed,
        sun_boost=0.52 + 0.34 * tone, edge_strength=0.30,
        face_excl_mask=face_excl_mask, plane_bias=0.12 if tone > 0.65 else -0.14,
    )

    # Alternating broad flat-brush side leaves branching off at crisp V-angles (25-55 deg) with natural knee bend
    leaf_poses = []
    for li, (s_att, side_sgn, v_ang_deg, l_len, l_wid, knee_s, knee_fold_deg, is_lit) in enumerate(leaves):
        f_idx = float(np.clip(s_att, 0.05, 0.95)) * float(n_seg)
        i0 = min(n_seg - 1, int(math.floor(f_idx)))
        frac = f_idx - float(i0)
        lx = float(pts[i0, 0] * (1.0 - frac) + pts[i0 + 1, 0] * frac)
        ly = float(pts[i0, 1] * (1.0 - frac) + pts[i0 + 1, 1] * frac)
        stalk_ang = float(angs[i0])
        branch_ang = stalk_ang + float(side_sgn) * math.radians(v_ang_deg)

        leaf_pose = _eval_kinked_side_leaf_pose(
            x_root=lx, y_root=ly, length=l_len,
            branch_angle_rad=branch_ang, knee_s=knee_s,
            knee_fold_rad=math.radians(knee_fold_deg),
            width_base=l_wid, t_sec=t_wind, depth=depth,
            blade_seed=seed + 7.3 * (li + 1), x_span=float(W),
            gust_settle=gust_settle, wind_amp=0.24, n_segments=7,
        )
        leaf_poses.append(leaf_pose)

        if is_lit:
            c_rt = _C_SAGE_LO
            c_un = _C_MOSS_MID
            c_md = _C_SUN_LO
            c_sn = _C_SUN_HI
            s_boost = 0.86
            p_bias = 0.24
        else:
            c_rt = _C_MOSS_DEEP
            c_un = _C_MOSS_MID
            c_md = _C_SAGE_LO
            c_sn = _C_SAGE_HI * 0.55 + _C_OCHRE_MID * 0.45
            s_boost = 0.48
            p_bias = -0.14

        _draw_cantilever_ribbon_blade(
            canvas, leaf_pose,
            c_root=c_rt, c_under=c_un, c_mid=c_md, c_sun=c_sn, c_edge=_C_SUN_EDGE,
            alpha=0.94 * float(alpha_scale), blade_seed=seed + 7.3 * (li + 1),
            sun_boost=s_boost, edge_strength=0.42 if is_lit else 0.16,
            face_excl_mask=face_excl_mask, plane_bias=p_bias,
        )

    return {"stalk_pose": stalk_pose, "leaf_poses": leaf_poses}


def _draw_wispy_seed_head(
    canvas: np.ndarray,
    pose: dict,
    s: float,
    draw_stamp,
    fp_b: list,
    blade_seed: float = 0.0,
):
    """Draw a delicate wispy botanical grass seed-head along the upper 24% of a slender cantilever stalk."""
    pts = pose["points"]
    n_seg = pts.shape[0] - 1
    if n_seg < 3:
        return
    c_seed_lit = np.array([0.928, 0.892, 0.642], dtype=np.float32)
    c_seed_mid = np.array([0.785, 0.752, 0.435], dtype=np.float32)
    start_i = max(1, int(round(n_seg * 0.72)))
    for k, si in enumerate(range(start_i, n_seg + 1)):
        px = float(pts[si, 0])
        py = float(pts[si, 1])
        t_head = float(si - start_i) / float(max(1, n_seg - start_i))
        ang = float(pose["angles"][min(si, n_seg - 1)])
        side = 1.0 if ((k + int(blade_seed)) % 2 == 0) else -1.0
        off = (1.6 + 1.4 * (1.0 - 0.5 * t_head)) * s
        nx = -math.sin(ang) * side * off
        ny = math.cos(ang) * side * off
        rx = (3.6 - 1.2 * t_head) * s
        ry = (1.7 - 0.4 * t_head) * s
        col = c_seed_lit if (k % 2 == 0) else c_seed_mid
        draw_stamp(canvas, px + nx, py + ny, rx, ry, ang + 0.32 * side, fp_b[(k + int(blade_seed)) % len(fp_b)], col, alpha_scale=0.84)


def _ridge_y(x_px, W: int, H: int = 720) -> np.ndarray:
    """Round 75: Smooth ascending hillside horizon contour with slightly eased right-side meadow crest
    so the cerulean sky & ragged cumulus banks breathe naturally behind Amy (y ~ 0.32..0.47)."""
    s = float(H) / 720.0
    u = np.asarray(x_px, dtype=np.float32) / float(W)
    return ((338.0 - 110.0 * u - 14.0 * np.sin(math.pi * u)) * s).astype(np.float32)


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

    # 2) Round 23: Continuous 3-tier botanical cantilever meadow bed (horizon-crest, mid-meadow, foreground)
    #    - Horizon-crest tier (~92 blades spanning full width along _ridge_y, never a flat ruler edge!)
    #    - Mid-meadow nestling tier (~255 blades + ~75 hollow-cradle blades cradling Amy's dress & hair)
    #    - Wildflowers (~22 tiny crisp 4-5 petal flowers on cantilever stalks) & ~16 wispy seed-heads
    #    - Foreground hero botanical blades (~108 arching & drooping tapered ribbon blades across full bottom
    #      width + graceful asymmetric left/right arching reeds — ZERO stiff parallel vertical broom bunches!)
    horizon_blades = []
    n_hor = 92
    for hi in range(n_hor):
        u_h = -0.02 + (float(hi) + float(rng.uniform(0.12, 0.88))) * (1.04 / float(n_hor))
        x_root = u_h * float(W)
        ry = float(_ridge_y(x_root, W, H))
        y_root = ry + float(rng.uniform(2.0, 22.0)) * s
        counter = (float(rng.random()) < 0.24)
        base_lean = math.radians(float(rng.uniform(-24.0, -6.0)) if counter else float(rng.uniform(14.0, 44.0)))
        rest_droop = math.radians(float(rng.uniform(-34.0, -14.0)) if counter else float(rng.uniform(16.0, 46.0)))
        len_b = float(rng.uniform(36.0, 86.0)) * s
        wid_b = float(rng.uniform(3.0, 6.8)) * s
        stiff_b = float(rng.uniform(0.90, 1.28))
        sun_hi = math.exp(-(((u_h - 0.62) / 0.34) ** 2))
        tone_v = float(np.clip(0.56 + 0.24 * sun_hi + float(rng.uniform(-0.14, 0.14)), 0.18, 0.96))
        horizon_blades.append((
            y_root, x_root, y_root, 0.08 + float(rng.uniform(0.0, 0.14)),
            len_b, wid_b, -0.5 * math.pi + base_lean, rest_droop,
            stiff_b, tone_v, float(rng.uniform(0.0, 20.0)),
        ))
    horizon_blades.sort(key=lambda it: it[0])

    # Mid-meadow nestling tier (continuous across entire width, varied widths 3.5..11px, varied lean + cross-blades)
    bg_items = []
    n_strata = 15
    for si in range(n_strata):
        t_s = (si + 0.5) / float(n_strata)
        d_frac = t_s ** 1.16
        n_across = int(round(21 - 5 * (d_frac ** 0.7)))
        step_x = (float(W) + 70.0 * s) / float(max(n_across, 1))
        for xi in range(n_across):
            x_root = -35.0 * s + (xi + float(rng.uniform(0.10, 0.90))) * step_x
            xr_cl = int(np.clip(round(x_root), 0, W - 1))
            ry = float(_ridge_y(x_root, W, H))
            y_root = ry + 12.0 * s + d_frac * (float(H) + 28.0 * s - ry) + float(rng.uniform(-11.0, 11.0)) * s
            if y_root < ry + 8.0 * s:
                y_root = ry + 8.0 * s
            u_x = x_root / float(W)
            ay = float(amy_top[xr_cl])

            cl_ph = math.sin((x_root / s) * 0.020 + d_frac * 7.0) + 0.50 * math.cos((x_root / s) * 0.046 - d_frac * 9.0)
            in_bx = 1.0 if x_root < 1090.0 * s else max(0.0, 1.0 - (x_root - 1090.0 * s) / (180.0 * s))
            ao_nest = float(np.clip((y_root - (ay - 68.0 * s)) / (85.0 * s), 0.0, 1.0)) * in_bx

            wid_b = (3.6 + 6.8 * (d_frac ** 0.95)) * float(rng.uniform(0.76, 1.24)) * s
            len_b = (58.0 + 108.0 * (d_frac ** 1.02)) * float(rng.uniform(0.76, 1.30)) * (1.0 + 0.12 * cl_ph) * s

            # Natural botanical arch directions: ~72% leaning with breeze + ~28% counter-leaning cross-blades
            counter = (float(rng.random()) < 0.28)
            if counter:
                lean_deg = float(rng.uniform(-36.0, -8.0))
                droop_deg = float(rng.uniform(-50.0, -18.0))
            else:
                lean_deg = 16.0 + 20.0 * max(0.0, 1.0 - d_frac / 0.72) + 8.5 * cl_ph + float(rng.uniform(-10.0, 12.0))
                droop_deg = float(rng.uniform(22.0, 58.0))
            ang = -0.5 * math.pi + math.radians(lean_deg)
            rest_droop = math.radians(droop_deg)
            stiff_b = float(rng.uniform(0.78, 1.22))

            cloud_sh = math.exp(-(((u_x - 0.28) / 0.25) ** 2 + ((d_frac - 0.42) / 0.24) ** 2))
            sun_hi = math.exp(-(((u_x - 0.62) / 0.30) ** 2 + ((d_frac - 0.22) / 0.20) ** 2))
            sun_rim = math.exp(-(((u_x - 0.48) / 0.38) ** 2 + ((d_frac - 0.60) / 0.16) ** 2))
            tone_v = float(np.clip(
                0.54 + 0.24 * sun_hi + 0.16 * sun_rim - 0.30 * cloud_sh + float(rng.uniform(-0.12, 0.12)),
                0.10, 1.0,
            ))
            root_sh = float(np.clip(0.28 + 0.34 * d_frac + 0.42 * ao_nest + 0.22 * cloud_sh, 0.18, 0.94))
            bg_items.append((
                y_root, 0, x_root, y_root, ang, rest_droop, len_b, wid_b,
                root_sh, tone_v, d_frac, stiff_b, float(rng.uniform(0.0, 30.0)), False,
            ))

    # ~75 lush hollow-cradle botanical blades wrapping around Amy's back, neck & hair
    for ci in range(75):
        x_root = float(rng.uniform(-18.0 * s, W + 22.0 * s))
        xr_cl = int(np.clip(round(x_root), 0, W - 1))
        ay = float(amy_top[xr_cl])
        if x_root < 1070.0 * s:
            y_root = ay + float(rng.uniform(-72.0, 88.0)) * s
        else:
            y_root = float(rng.uniform(415.0 * s, H + 28.0 * s))
        ry = float(_ridge_y(x_root, W, H))
        if y_root < ry + 26.0 * s:
            continue
        d_frac = float(np.clip((y_root - ry) / max(float(H) + 30.0 * s - ry, 1.0), 0.38, 1.0))
        is_sh = (ci % 3 == 0)
        wid_b = float(rng.uniform(5.2, 10.6)) * s
        len_b = float(rng.uniform(86.0, 165.0)) * s
        counter = (float(rng.random()) < 0.32)
        lean_deg = float(rng.uniform(-34.0, -6.0)) if counter else float(rng.uniform(12.0, 42.0))
        droop_deg = float(rng.uniform(-54.0, -22.0)) if counter else float(rng.uniform(24.0, 62.0))
        root_sh = float(rng.uniform(0.72, 0.95)) if is_sh else float(rng.uniform(0.40, 0.72))
        tone_v = float(rng.uniform(0.24, 0.48)) if is_sh else float(rng.uniform(0.60, 0.96))
        bg_items.append((
            y_root, 0, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, root_sh, tone_v, d_frac, float(rng.uniform(0.76, 1.15)), float(rng.uniform(0.0, 30.0)), False,
        ))

    # 16 wispy grass seed-heads on slender flexible cantilever stalks embedded in the mid-meadow
    for shi in range(16):
        u_sh = 0.05 + (float(shi) + float(rng.uniform(0.15, 0.85))) * (0.90 / 16.0)
        x_root = u_sh * float(W)
        ry = float(_ridge_y(x_root, W, H))
        d_sh = float(rng.uniform(0.16, 0.62))
        y_root = ry + 18.0 * s + d_sh * (float(H) - ry - 95.0 * s)
        lean_deg = float(rng.uniform(10.0, 34.0)) if (shi % 4 != 0) else float(rng.uniform(-24.0, -8.0))
        droop_deg = float(rng.uniform(28.0, 52.0)) if lean_deg >= 0.0 else float(rng.uniform(-48.0, -24.0))
        bg_items.append((
            y_root + 4.0 * s, 2, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            float(rng.uniform(76.0, 128.0)) * s, float(rng.uniform(2.2, 3.4)) * s,
            0.48, 0.76, d_sh, float(rng.uniform(0.64, 0.82)), float(shi) * 1.7 + 0.5, True,
        ))

    # Round 75: Restrained, small painterly white daisy wildflowers (#FFFDF5 with tiny ochre centers)
    # scattered naturally across the sunlit olive-ochre meadow around Amy (avoiding her face!)
    flower_specs = [
        (0.06, 0.22, 4.8), (0.10, 0.34, 5.2), (0.13, 0.16, 4.2), (0.17, 0.26, 4.8),
        (0.19, 0.12, 4.4), (0.23, 0.38, 5.4), (0.25, 0.19, 5.0), (0.28, 0.46, 5.6),
        (0.31, 0.14, 4.4), (0.34, 0.32, 5.0), (0.38, 0.44, 5.4), (0.41, 0.20, 4.6),
        (0.45, 0.34, 5.0), (0.48, 0.15, 4.2), (0.51, 0.40, 5.2), (0.55, 0.24, 4.8),
        (0.58, 0.14, 4.2), (0.62, 0.30, 4.8), (0.65, 0.19, 4.6), (0.69, 0.36, 5.0),
        (0.73, 0.22, 4.6), (0.76, 0.15, 4.2), (0.79, 0.46, 5.4), (0.82, 0.12, 4.2),
        (0.84, 0.34, 5.2), (0.87, 0.24, 5.0), (0.89, 0.50, 5.6), (0.92, 0.38, 5.2),
        (0.95, 0.56, 5.6), (0.14, 0.52, 5.6), (0.20, 0.58, 5.8), (0.44, 0.54, 5.4),
    ]
    for fi, (fx_u, fd_u, frad) in enumerate(flower_specs):
        fx = fx_u * float(W)
        ry = float(_ridge_y(fx, W, H))
        fy = ry + 18.0 * s + fd_u * (float(H) - ry - 52.0 * s)
        bg_items.append((
            fy + 8.0 * s, 1,
            fx, fy, frad * s, float(rng.uniform(0.0, 2.0 * math.pi)),
            int(fi % 8), fd_u, float(fi) * 1.13,
        ))

    # Round 105: Additional crisp tiny sunlit white wildflowers using dedicated RNG (zero RNG drift on fg_items!)
    rng_r105_fl = np.random.default_rng(10505031)
    r105_flower_specs = [
        (0.08, 0.44, 4.6), (0.26, 0.30, 4.4), (0.36, 0.22, 4.4),
        (0.53, 0.30, 4.4), (0.74, 0.32, 4.6), (0.90, 0.28, 4.6),
    ]
    for fi105, (fx_u, fd_u, frad) in enumerate(r105_flower_specs):
        fx = fx_u * float(W)
        ry = float(_ridge_y(fx, W, H))
        fy = ry + 18.0 * s + fd_u * (float(H) - ry - 52.0 * s)
        bg_items.append((
            fy + 8.0 * s, 1,
            fx, fy, frad * s, float(rng_r105_fl.uniform(0.0, 2.0 * math.pi)),
            int((fi105 + 3) % 8), fd_u, float(fi105 + 40) * 1.13,
        ))

    # Round 122: 4 delicate scattered cream-white wildflower dabs across the sunlit mid-ground & upper-right
    # meadow hill strictly clear of Amy's face/cheek & hair (dedicated RNG -> zero RNG drift, exact 0.0 hold stillness!)
    rng_r122_fl = np.random.default_rng(12205031)
    r122_flower_specs = [
        (0.32, 0.25, 4.3), (0.64, 0.24, 4.4), (0.81, 0.22, 4.4), (0.91, 0.34, 4.5),
    ]
    for fi122, (fx_u, fd_u, frad) in enumerate(r122_flower_specs):
        fx = fx_u * float(W)
        ry = float(_ridge_y(fx, W, H))
        fy = ry + 18.0 * s + fd_u * (float(H) - ry - 52.0 * s)
        bg_items.append((
            fy + 8.0 * s, 1,
            fx, fy, frad * s, float(rng_r122_fl.uniform(0.0, 2.0 * math.pi)),
            int((fi122 + 5) % 8), fd_u, float(fi122 + 60) * 1.13,
        ))

    bg_items.sort(key=lambda it: it[0])

    # 3) Round 25: Asymmetric, crossing broad flat-brush foreground botanical reeds (breaks up parallel ribs!)
    #    - 54 broad lower-foreground ribbon blades (7-16px at working res, fuller flat-brush mid-belly tapering
    #      smoothly to crisp pointed tips, clear two-tone golden-olive/olive-moss mid-rib fold)
    #    - ONLY 2 tall sky-reaching hero reeds on the far left (y ~ 0.18-0.30) at distinct heights & diverging
    #      arch curvatures, PLUS 2 mid-height diagonal crossing left foreground blades (leaning both left & right
    #      in the lower-left corner / over the lower dress hem, staying below the sky ridge!)
    #    - 2 asymmetric mid-tall crossing reeds on the far right (one rising gently behind Amy's dark hair,
    #      one shorter arching inward from the bottom-right corner at a crossing angle)
    #    - Strict clearance around Amy's sculpted sunlit face, cheek & slender neck!
    fg_items = []

    # 3a) Continuous lower foreground bed spanning entire bottom width (54 broad flat-brush ribbon blades)
    n_fg_bed = 54
    for fbi in range(n_fg_bed):
        u_f = -0.03 + (float(fbi) + float(rng.uniform(0.12, 0.88))) * (1.06 / float(n_fg_bed))
        x_root = u_f * float(W)
        # Keep blades under Amy's sculpted face/neck shorter & sweeping away from her cheek
        near_face = (0.55 <= u_f <= 0.74)
        y_root = float(H) + float(rng.uniform(6.0, 30.0)) * s
        if near_face:
            len_b = float(rng.uniform(64.0, 118.0)) * s
            wid_b = float(rng.uniform(9.5, 16.5)) * s
            lean_deg = float(rng.uniform(-42.0, -18.0)) if u_f < 0.64 else float(rng.uniform(22.0, 46.0))
            droop_deg = float(rng.uniform(-56.0, -28.0)) if u_f < 0.64 else float(rng.uniform(32.0, 62.0))
            flat_full = 0.78
        elif u_f < 0.55:
            # Lower-left and lower-center broad flat-brush blades sweeping organically over lower edge of Amy's dress
            len_b = float(rng.uniform(135.0, 265.0)) * s
            wid_b = float(rng.uniform(13.5, 24.5)) * s
            counter = (float(rng.random()) < 0.42)
            if counter:
                lean_deg = float(rng.uniform(-38.0, -10.0))
                droop_deg = float(rng.uniform(-72.0, -34.0))
            else:
                lean_deg = float(rng.uniform(14.0, 44.0))
                droop_deg = float(rng.uniform(38.0, 78.0))
            flat_full = 0.85
        else:
            # Lower-right broad flat-brush blades framing Amy's flowing dark hair
            len_b = float(rng.uniform(130.0, 270.0)) * s
            wid_b = float(rng.uniform(13.0, 23.5)) * s
            counter = (float(rng.random()) < 0.54)
            if counter:
                lean_deg = float(rng.uniform(-36.0, -10.0))
                droop_deg = float(rng.uniform(-68.0, -34.0))
            else:
                lean_deg = float(rng.uniform(10.0, 36.0))
                droop_deg = float(rng.uniform(32.0, 66.0))
            flat_full = 0.84
        depth_fg = float(rng.uniform(0.72, 0.96))
        stiff_b = float(rng.uniform(0.74, 1.12))
        tone_v = float(rng.uniform(0.36, 0.96))
        fg_items.append((
            depth_fg, x_root, y_root, -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, stiff_b, tone_v, float(rng.uniform(0.0, 40.0)), flat_full,
        ))

    # 3b-hero) Round 26: Natural upright/gently-curved left-foreground reed accents integrated with the
    #          5 branching reed stalks (NO giant windshield-wiper parabolas!), keeping 2 taller sky-touching
    #          stalks with distinct heights & diverging leans + 2 lower-left crossing leaves!
    left_hero_specs = [
        # (u_root, y_root_off, len_px, wid_px, lean_deg, droop_deg, stiff, tone, depth, seed)
        (0.064, 24.0, 706.0, 18.0,   4.0,  34.0, 1.05, 0.86, 0.96,  7.4),   # tall natural upright-curving left reed
        (0.142, 24.0, 616.0, 16.5,  -8.0, -24.0, 1.02, 0.74, 0.94, 11.8),   # shorter diverging crossing reed
        (0.018, 22.0, 488.0, 17.5,  28.0,  48.0, 0.95, 0.82, 0.95,  3.1),   # low-left broad leaf sweeping over dress hem
        (0.205, 22.0, 474.0, 17.0, -26.0, -44.0, 0.96, 0.68, 0.93, 21.5),   # crossing diagonally leftward at lower-left
    ]
    for (u_hl, y_off, len_hl, wid_hl, lean_hl, droop_hl, st_hl, tn_hl, d_hl, sd_hl) in left_hero_specs:
        fg_items.append((
            d_hl, u_hl * float(W), float(H) + y_off * s,
            -0.5 * math.pi + math.radians(lean_hl), math.radians(droop_hl),
            len_hl * s, wid_hl * s, st_hl, tn_hl, sd_hl, 0.86,
        ))

    # 3b-support) 12 natural shorter varied-angle broad left-foreground tufts (crossing diagonally left & right!)
    for lri in range(12):
        u_lr = -0.01 + float(rng.beta(1.15, 1.75)) * 0.30
        x_root = u_lr * float(W)
        y_root = float(H) + float(rng.uniform(8.0, 28.0)) * s
        len_b = float(rng.uniform(165.0, 315.0)) * s
        wid_b = float(rng.uniform(14.5, 23.0)) * s
        if lri % 2 == 0:
            lean_deg = float(rng.uniform(-34.0, -10.0))
            droop_deg = float(rng.uniform(-54.0, -26.0))
        else:
            lean_deg = float(rng.uniform(16.0, 42.0))
            droop_deg = float(rng.uniform(34.0, 62.0))
        fg_items.append((
            float(rng.uniform(0.78, 0.94)), x_root, y_root,
            -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, float(rng.uniform(0.84, 1.15)), float(rng.uniform(0.36, 0.94)),
            float(rng.uniform(0.0, 40.0)), 0.84,
        ))

    # 3c-hero) Round 26: Lush right-bank framing reeds rising behind Amy's dark hair with natural gentle bend
    right_hero_specs = [
        # (u_root, y_root_off, len_px, wid_px, lean_deg, droop_deg, stiff, tone, depth, seed)
        (0.882, 18.0, 520.0, 19.5,  12.0,  38.0, 0.96, 0.80, 0.95, 26.3),   # rises gently behind Amy's dark hair
        (0.966, 20.0, 480.0, 18.5, -20.0, -48.0, 0.94, 0.88, 0.97, 31.7),   # crossing reed arching inward from bottom-right
    ]
    for (u_hr, y_off, len_hr, wid_hr, lean_hr, droop_hr, st_hr, tn_hr, d_hr, sd_hr) in right_hero_specs:
        fg_items.append((
            d_hr, u_hr * float(W), float(H) + y_off * s,
            -0.5 * math.pi + math.radians(lean_hr), math.radians(droop_hr),
            len_hr * s, wid_hr * s, st_hr, tn_hr, sd_hr, 0.86,
        ))

    # 3c-support) 16 lush right-foreground & right-bank tufts cradling Amy's flowing dark hair
    for rri in range(16):
        u_rr = 1.01 - float(rng.beta(1.05, 1.60)) * 0.28
        x_root = u_rr * float(W)
        y_root = float(H) + float(rng.uniform(6.0, 26.0)) * s
        len_b = float(rng.uniform(195.0, 365.0)) * s
        wid_b = float(rng.uniform(14.0, 22.5)) * s
        if rri % 3 == 0:
            lean_deg = float(rng.uniform(8.0, 24.0))
            droop_deg = float(rng.uniform(28.0, 56.0))
        else:
            lean_deg = float(rng.uniform(-24.0, -6.0))
            droop_deg = float(rng.uniform(-58.0, -28.0))
        fg_items.append((
            float(rng.uniform(0.76, 0.95)), x_root, y_root,
            -0.5 * math.pi + math.radians(lean_deg), math.radians(droop_deg),
            len_b, wid_b, float(rng.uniform(0.84, 1.16)), float(rng.uniform(0.32, 0.94)),
            float(rng.uniform(0.0, 40.0)), 0.84,
        ))

    fg_items.sort(key=lambda it: it[0])
    _PAINTERLY_CACHE[cache_key] = (rib_strokes, horizon_blades, bg_items, fg_items)
    return _PAINTERLY_CACHE[cache_key]


def _paint_painterly_sky_and_clouds(canvas: np.ndarray, W: int, H: int, sky: dict, brushes: dict,
                                    amy_top: np.ndarray, cloud_dx: float, draw_curved_stroke):
    """Layer 1: Unified 05-01c / 05-02 dry-brush gouache sky + hog-bristle clouds drifting gently rightward."""
    s = float(H) / 720.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ry_row = _ridge_y(np.arange(W, dtype=np.float32), W, H)
    ry_2d = ry_row[None, :]

    # Round 79..109 + Round 116 + Round 128 + Round 130 + Round 136: Deepened upper-sky zenith cerulean
    # (#5F98CC -> #B6D6EA-anchored, all hues > 204.0 deg, 0% cyan_teal!) with soft pale luminous horizon transition
    c_zen = (sky["zenith"].astype(np.float32) * 0.08 + np.array([0.372, 0.596, 0.802], dtype=np.float32) * 0.92).astype(np.float32)  # #5F98CC Round 136 deepened summer cerulean zenith (hue ~208.7 deg)
    c_mid = (sky["mid_sky"].astype(np.float32) * 0.08 + np.array([0.534, 0.722, 0.872], dtype=np.float32) * 0.92).astype(np.float32)  # Round 136 summer cerulean mid-sky (hue ~206.5 deg)
    c_hor = (sky["horizon"].astype(np.float32) * 0.08 + np.array([0.692, 0.822, 0.912], dtype=np.float32) * 0.92).astype(np.float32)  # #B6D6EA-anchored soft pale luminous horizon cerulean (hue ~204.5 deg)
    c_sun_glow = np.array([0.958, 0.942, 0.886], dtype=np.float32)
    sky_t = np.clip(yy / np.maximum(ry_2d + 22.0 * s, 1.0), 0.0, 1.0)
    t1 = np.clip(sky_t / 0.46, 0.0, 1.0)[..., None]
    t2 = np.clip((sky_t - 0.46) / 0.54, 0.0, 1.0)[..., None]
    canvas[:] = np.where(sky_t[..., None] < 0.46, c_zen * (1.0 - t1) + c_mid * t1, c_mid * (1.0 - t2) + c_hor * t2)
    # Round 81..116 + Round 128 + Round 132: Softened, lightened pale misty horizon band (#B8D4E6, hue ~205.4 deg,
    # 0% cyan_teal) transitioning gently into open summer cerulean sky pockets between chunkier cumulus banks!
    haze_band = np.exp(-(((ry_2d - yy) / max(94.0 * s, 1.0)) ** 2)) * np.clip((ry_2d + 10.0 * s - yy) / max(12.0 * s, 1.0), 0.0, 1.0)
    warm_mist_band = np.exp(-(((ry_2d - 10.0 * s - yy) / max(52.0 * s, 1.0)) ** 2)) * np.clip((ry_2d + 10.0 * s - yy) / max(10.0 * s, 1.0), 0.0, 1.0)
    c_hor_haze = np.array([0.718, 0.824, 0.902], dtype=np.float32)       # #B8D4E6-anchored Round 132 pale misty horizon band (hue 205.4 deg > 203.0)
    c_hor_warm_mist = np.array([0.946, 0.938, 0.902], dtype=np.float32)  # Round 132 luminous sun-warmed atmospheric mist
    c_r138_hor_azure = np.array([0.761, 0.863, 0.922], dtype=np.float32) # #C2DCEB Round 138 soft pale-azure horizon glow (hue 204.2 deg > 203.0, 0% cyan_teal)
    canvas[:] = canvas * (1.0 - 0.38 * haze_band[..., None]) + c_hor_haze[None, None, :] * (0.38 * haze_band[..., None])
    canvas[:] = canvas * (1.0 - 0.22 * warm_mist_band[..., None]) + c_hor_warm_mist[None, None, :] * (0.22 * warm_mist_band[..., None])
    r138_hor_glow = (
        np.exp(-(((ry_2d - 16.0 * s - yy) / max(64.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 8.0 * s - yy) / max(10.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    canvas[:] = canvas * (1.0 - 0.16 * r138_hor_glow[..., None]) + c_r138_hor_azure[None, None, :] * (0.16 * r138_hor_glow[..., None])
    # Round 146: Gentle pale-turquoise-azure / warm-cream atmospheric horizon haze just above the meadow ridge
    # (hue 204.9 deg & warm cream 43 deg -> 0% cyan_teal, softly bridging sky into golden-olive ridge!)
    c_r146_hor_aqua  = np.array([0.768, 0.858, 0.922], dtype=np.float32)  # #C4DBEB gentle pale-turquoise-azure horizon haze (hue 204.9 deg)
    c_r146_hor_cream = np.array([0.961, 0.937, 0.878], dtype=np.float32)  # #F5EFE0 warm-cream sunlit horizon mist
    r146_hor_env = (
        np.exp(-(((ry_2d - 12.0 * s - yy) / max(58.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 6.0 * s - yy) / max(9.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    r146_cream_env = (
        np.exp(-(((ry_2d - 5.0 * s - yy) / max(32.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 4.0 * s - yy) / max(8.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    canvas[:] = canvas * (1.0 - 0.10 * r146_hor_env[..., None]) + c_r146_hor_aqua[None, None, :] * (0.10 * r146_hor_env[..., None])
    canvas[:] = canvas * (1.0 - 0.08 * r146_cream_env[..., None]) + c_r146_hor_cream[None, None, :] * (0.08 * r146_cream_env[..., None])
    # Round 148: Soft pale-cerulean horizon haze (#C0DAEC, hue 204.5 deg -> 0% cyan_teal) gently cushioning
    # the lower sky band directly above the sunlit meadow ridge
    c_r148_hor_cerulean = np.array([0.753, 0.855, 0.925], dtype=np.float32)  # #C0DAEC pale-cerulean horizon haze (hue 204.5 deg)
    r148_hor_env = (
        np.exp(-(((ry_2d - 18.0 * s - yy) / max(62.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 6.0 * s - yy) / max(10.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    canvas[:] = canvas * (1.0 - 0.11 * r148_hor_env[..., None]) + c_r148_hor_cerulean[None, None, :] * (0.11 * r148_hor_env[..., None])
    # Round 150: Subtle luminous warm-cerulean & cream horizon transition cushioning the lower sky-to-meadow seam
    # (hue 204.6 deg & warm cream -> 0% cyan_teal, keeping daylight_arc_luma_std <= 0.0138!)
    c_r150_hor_luminous = np.array([0.804, 0.886, 0.941], dtype=np.float32)  # #CDE2F0 luminous pale-cerulean horizon bridge (hue 204.6 deg)
    c_r150_hor_warm     = np.array([0.973, 0.949, 0.886], dtype=np.float32)  # #F8F2E2 sunlit warm-cream horizon transition
    r150_hor_sky_env = (
        np.exp(-(((ry_2d - 10.0 * s - yy) / max(46.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 5.0 * s - yy) / max(8.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    r150_hor_warm_env = (
        np.exp(-(((ry_2d - 4.0 * s - yy) / max(24.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 3.0 * s - yy) / max(7.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    canvas[:] = canvas * (1.0 - 0.075 * r150_hor_sky_env[..., None]) + c_r150_hor_luminous[None, None, :] * (0.075 * r150_hor_sky_env[..., None])
    canvas[:] = canvas * (1.0 - 0.060 * r150_hor_warm_env[..., None]) + c_r150_hor_warm[None, None, :] * (0.060 * r150_hor_warm_env[..., None])
    # Round 152: Soft painterly horizontal gouache sky-to-horizon wash (#79ADD6 zenith -> #BDD5E8 horizon haze,
    # hue >= 206.5 deg -> 0% cyan_teal) behind flat-bottomed cumulus puffs
    c_r152_sky_zenith  = np.array([0.475, 0.678, 0.839], dtype=np.float32)  # #79ADD6 soft cerulean zenith wash (hue 206.5 deg)
    c_r152_sky_horizon = np.array([0.741, 0.835, 0.910], dtype=np.float32)  # #BDD5E8 soft horizon haze wash (hue 206.5 deg)
    r152_sky_t = np.clip(yy / np.maximum(ry_2d, 1.0), 0.0, 1.0).astype(np.float32)
    r152_horiz_brush = np.clip(
        0.58
        + 0.26 * np.sin((yy / max(7.2 * s, 1.0)) + 0.55 * np.sin(xx / max(82.0 * s, 1.0)))
        + 0.16 * np.cos((yy / max(15.5 * s, 1.0)) - 0.35 * (xx / max(110.0 * s, 1.0))),
        0.15, 1.0,
    ).astype(np.float32)
    r152_sky_mask = np.clip((ry_2d + 4.0 * s - yy) / max(10.0 * s, 1.0), 0.0, 1.0).astype(np.float32)
    r152_wash_col = (
        c_r152_sky_zenith[None, None, :] * (1.0 - r152_sky_t[..., None])
        + c_r152_sky_horizon[None, None, :] * r152_sky_t[..., None]
    ).astype(np.float32)
    r152_wash_w = (0.070 * r152_horiz_brush * r152_sky_mask)[..., None]
    canvas[:] = canvas * (1.0 - r152_wash_w) + r152_wash_col * r152_wash_w
    # Round 154: Soft gouache sky/horizon balance (#74A8D2 zenith -> #C2D9EB horizon, hue >= 206.3 deg -> 0% cyan_teal)
    # keeping flat-bottomed clouds with cool blue-grey undersides cleanly balanced against the meadow crest
    c_r154_sky_zenith  = np.array([0.455, 0.659, 0.824], dtype=np.float32)  # #74A8D2 soft cerulean zenith (hue 206.8 deg)
    c_r154_sky_horizon = np.array([0.761, 0.851, 0.922], dtype=np.float32)  # #C2D9EB soft luminous horizon (hue 206.3 deg)
    r154_sky_brush = np.clip(
        0.55 + 0.30 * np.cos((yy / max(9.4 * s, 1.0)) + 0.45 * np.sin(xx / max(96.0 * s, 1.0)))
        + 0.15 * np.sin((yy / max(18.0 * s, 1.0)) + 0.30 * (xx / max(124.0 * s, 1.0))),
        0.18, 1.0,
    ).astype(np.float32)
    r154_wash_col = (
        c_r154_sky_zenith[None, None, :] * (1.0 - r152_sky_t[..., None])
        + c_r154_sky_horizon[None, None, :] * r152_sky_t[..., None]
    ).astype(np.float32)
    r154_wash_w = (0.045 * r154_sky_brush * r152_sky_mask)[..., None]
    canvas[:] = canvas * (1.0 - r154_wash_w) + r154_wash_col * r154_wash_w
    # Round 158: Slightly airier pale-cerulean horizon gradient (#7CB1DA upper -> #CBE0F0 pale-cerulean horizon haze,
    # hue >= 206.5 deg -> 0% cyan_teal) behind sculptural cumulus clouds
    c_r158_sky_upper   = np.array([0.486, 0.694, 0.855], dtype=np.float32)  # #7CB1DA airy cerulean upper sky (hue 206.5 deg)
    c_r158_sky_horizon = np.array([0.796, 0.878, 0.941], dtype=np.float32)  # #CBE0F0 airier pale-cerulean horizon haze (hue 206.5 deg)
    r158_hor_band = np.clip((r152_sky_t - 0.34) / 0.66, 0.0, 1.0).astype(np.float32)
    r158_sky_col = (
        c_r158_sky_upper[None, None, :] * (1.0 - r158_hor_band[..., None])
        + c_r158_sky_horizon[None, None, :] * r158_hor_band[..., None]
    ).astype(np.float32)
    r158_sky_w = ((0.036 + 0.046 * r158_hor_band) * r154_sky_brush * r152_sky_mask)[..., None]
    canvas[:] = canvas * (1.0 - r158_sky_w) + r158_sky_col * r158_sky_w
    # Round 170: Airier pale-cerulean (#D4E7F5, hue 205.4 deg > 202 deg) / warm-cream (#FAF4E6) atmospheric haze
    # softening the lower horizon sky band just above the meadow crest (0% cyan_teal, zenith sky crisp!)
    c_r170_hor_cerulean = np.array([0.831, 0.906, 0.961], dtype=np.float32)  # #D4E7F5 airy pale-cerulean horizon haze (hue 205.4 deg)
    c_r170_hor_cream    = np.array([0.980, 0.957, 0.902], dtype=np.float32)  # #FAF4E6 warm-cream atmospheric horizon mist
    r170_hor_cer_env = (
        np.exp(-(((ry_2d - 14.0 * s - yy) / max(54.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 6.0 * s - yy) / max(9.0 * s, 1.0), 0.0, 1.0)
        * (0.72 + 0.28 * r154_sky_brush)
    ).astype(np.float32)
    r170_hor_crm_env = (
        np.exp(-(((ry_2d - 5.0 * s - yy) / max(26.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 4.0 * s - yy) / max(7.0 * s, 1.0), 0.0, 1.0)
        * (0.74 + 0.26 * r152_horiz_brush)
    ).astype(np.float32)
    canvas[:] = canvas * (1.0 - 0.095 * r170_hor_cer_env[..., None]) + c_r170_hor_cerulean[None, None, :] * (0.095 * r170_hor_cer_env[..., None])
    canvas[:] = canvas * (1.0 - 0.065 * r170_hor_crm_env[..., None]) + c_r170_hor_cream[None, None, :] * (0.065 * r170_hor_crm_env[..., None])
    # Round 176: Subtle warm-cream (#EBF0EC / #F4F1E0) horizontal atmospheric gouache glow wisps along the
    # pale cerulean sky just above the meadow ridge (y in [0.22, 0.34], 0% cyan_teal, static -> 0.0 hold drift!)
    c_r176_wisp_cool = np.array([0.922, 0.941, 0.925], dtype=np.float32)  # #EBF0EC luminous misty-cream atmospheric glow wisp
    c_r176_wisp_warm = np.array([0.957, 0.945, 0.878], dtype=np.float32)  # #F4F1E0 sunlit warm-cream horizontal gouache glow wisp
    v_y_176 = (yy / max(float(H), 1.0)).astype(np.float32)
    r176_wisp_band = (
        np.clip((v_y_176 - np.float32(0.205)) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.355) - v_y_176) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((ry_2d + np.float32(2.0 * s) - yy) / max(np.float32(8.0 * s), np.float32(1.0)), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r176_wisp_stri = np.clip(
        0.44
        + 0.36 * np.sin((yy / max(4.8 * s, 1.0)) + 0.62 * np.sin(xx / max(116.0 * s, 1.0)))
        + 0.20 * np.cos((yy / max(9.6 * s, 1.0)) - 0.38 * (xx / max(142.0 * s, 1.0))),
        0.0, 1.0,
    ).astype(np.float32)
    r176_wisp_env_c = (0.068 * r176_wisp_band * r176_wisp_stri)[..., None]
    r176_wisp_env_w = (0.056 * r176_wisp_band * np.clip(1.0 - 0.45 * r176_wisp_stri, 0.20, 1.0) * r152_horiz_brush)[..., None]
    canvas[:] = canvas * (1.0 - r176_wisp_env_c) + c_r176_wisp_cool[None, None, :] * r176_wisp_env_c
    canvas[:] = canvas * (1.0 - r176_wisp_env_w) + c_r176_wisp_warm[None, None, :] * r176_wisp_env_w
    # Round 124 + Round 128: Open summer cerulean pocket across upper-mid & upper-right sky (hue 205.4 deg > 203.0 deg)
    ur_x_w = np.clip((xx / max(float(W), 1.0) - 0.32) / 0.44, 0.0, 1.0)
    ur_airy_band = (
        ur_x_w
        * np.exp(-(((ry_2d - 22.0 * s - yy) / max(108.0 * s, 1.0)) ** 2))
        * np.clip((ry_2d + 10.0 * s - yy) / max(12.0 * s, 1.0), 0.0, 1.0)
    ).astype(np.float32)
    c_r124_ur_airy = np.array([0.676, 0.804, 0.898], dtype=np.float32)  # Round 128 #A8CBE4-anchored airy cerulean UR pocket (hue 205.4 deg > 203.0)
    canvas[:] = canvas * (1.0 - 0.22 * ur_airy_band[..., None]) + c_r124_ur_airy[None, None, :] * (0.22 * ur_airy_band[..., None])
    # Subtle warm upper-left Swedish summer sunlit atmospheric glow in open sky
    u_nx = (xx / max(float(W), 1.0)) * 2.0 - 1.0
    v_ny = yy / max(float(H), 1.0)
    sun_w = (0.14 * np.exp(-(((u_nx + 0.52) * 0.85) ** 2 + ((v_ny - 0.18) * 1.15) ** 2) / 0.52))[..., None].astype(np.float32)
    canvas[:] = canvas * (1.0 - sun_w) + c_sun_glow[None, None, :] * sun_w

    cld_b = brushes["cloud"]
    cld_v = brushes.get("cloud_val")
    flt_b = brushes["flat"]
    flt_v = brushes.get("flat_val")
    brd_b = brushes.get("broad_drag", cld_b)
    brd_v = brushes.get("broad_drag_val", cld_v)

    rng_s = np.random.default_rng(3050388)
    for si in range(42):
        sy = float(rng_s.uniform(-14.0, 330.0)) * s
        sx0 = float(rng_s.uniform(-120.0 * s, W * 0.74))
        sl = float(rng_s.uniform(300.0, 600.0)) * s
        st = float(np.clip(sy / (310.0 * s), 0.0, 1.0))
        mist_k = float(np.clip((st - 0.42) / 0.58, 0.0, 1.0))
        scol = (c_zen * (1.0 - st) + c_hor * st) * (1.0 - 0.52 * mist_k) + c_hor_haze * (0.52 * mist_k)
        scol = np.clip(scol * float(rng_s.uniform(0.960, 1.045)), 0.05, 0.955).astype(np.float32)
        bi = si % len(flt_b)
        draw_curved_stroke(
            canvas, sx0, sy, sx0 + sl, sy - float(rng_s.uniform(-6.0, 14.0)) * s,
            float(rng_s.uniform(-8.0, 8.0)) * s, float(rng_s.uniform(28.0, 56.0)) * s,
            flt_b[bi] if (si % 2 == 0) else cld_b[bi % len(cld_b)], scol, None, 0.32,
            val_mod_tex=(flt_v[bi] if (si % 2 == 0) else cld_v[bi % len(cld_v)]), val_strength=0.048,
        )

    # Round 20 + Round 66 + Round 79 + Round 81 + Round 96 + Round 101 + Round 109 + Round 136 + Round 140 + Round 142:
    # Soft horizontal gouache sky-wash (#8EB6D3-harmonized upper cerulean graduating smoothly into #BCD2DF-harmonized
    # misty pale horizon with broad horizontal flat-brush streaks, hue > 206 deg, 0% cyan_teal, zero banding)!
    c_cerulean_hi   = np.array([0.737, 0.822, 0.890], dtype=np.float32)  # #BCD2DF-harmonized Round 142 misty pale horizon wash (hue 206.7 deg)
    c_cerulean_dp   = np.array([0.460, 0.635, 0.805], dtype=np.float32)  # softened summer cerulean zenith bridging into #8EB6D3 (hue 209.6 deg)
    c_r140_peri_mid = np.array([0.557, 0.710, 0.835], dtype=np.float32)  # #8EB6D3-harmonized Round 142 soft upper cerulean horizontal wash (hue 207.0 deg)
    for di in range(48):
        dy_s = float(rng_s.uniform(-6.0, 315.0)) * s
        dx0 = float(rng_s.uniform(-120.0 * s, W * 0.78))
        dlen = float(rng_s.uniform(340.0, 720.0)) * s
        dt = float(np.clip(dy_s / (295.0 * s), 0.0, 1.0))
        d_base = c_zen * (1.0 - dt) + c_hor_haze * dt
        d_tint = c_cerulean_dp * (1.0 - dt) + c_cerulean_hi * dt
        d_wash = c_r140_peri_mid * (1.0 - dt) + c_cerulean_hi * dt
        d_col0 = np.clip(0.28 * d_base + 0.36 * d_tint + 0.36 * d_wash, 0.05, 0.942).astype(np.float32)
        d_col1 = np.clip(d_col0 * float(rng_s.uniform(0.95, 1.04)), 0.05, 0.942).astype(np.float32)
        bi_d = di % len(brd_b)
        draw_curved_stroke(
            canvas, dx0, dy_s, dx0 + dlen, dy_s - float(rng_s.uniform(-2.5, 5.0)) * s,
            float(rng_s.uniform(-4.5, 4.5)) * s, float(rng_s.uniform(28.0, 56.0)) * s,
            flt_b[di % len(flt_b)] if (di % 4 != 0) else brd_b[bi_d],
            d_col0, d_col1, float(rng_s.uniform(0.26, 0.38)),
            val_mod_tex=(flt_v[di % len(flt_v)] if (di % 4 != 0 and flt_v is not None) else (brd_v[bi_d] if brd_v is not None else None)), val_strength=0.054,
            capillary_rim=0.0,
        )

    # Round 79: Bold, angular, wind-sheared gouache cumulus masses (upper-left & upper-right clusters)
    # featuring faceted cool periwinkle-slate shadow undersides (#9BB0CC) and warm-ivory sunlit tops (#FFF7E4)
    # replacing the 4 smooth oval pillowy cloud lozenges!
    c_rim = np.array([0.958, 0.941, 0.878], dtype=np.float32)       # #FFF7E4 warm-ivory sunlit top crest (palette-safe)
    c_crown = np.array([0.948, 0.928, 0.862], dtype=np.float32)     # warm-ivory sunlit facet plane
    c_lit = np.array([0.930, 0.908, 0.846], dtype=np.float32)       # luminous warm-ivory cumulus mass
    c_warm_mid = np.array([0.872, 0.854, 0.806], dtype=np.float32)  # warm pale-cream transitional facet
    c_shd = np.array([0.608, 0.690, 0.800], dtype=np.float32)       # #9BB0CC faceted cool periwinkle-slate underside
    c_under = np.array([0.518, 0.608, 0.742], dtype=np.float32)     # deeper faceted cool periwinkle-slate underside plane
    c_mid_bel = np.array([0.742, 0.796, 0.874], dtype=np.float32)   # cool periwinkle halftone facet bridge

    import stroke_engine as _se_cloud

    # Round 85..146 + Round 148 + Round 156 + Round 158 + Round 168: Sculptural multi-lobed gouache cumulus clusters with crisp calligraphic brush edges (笔锋),
    # fuller warm-cream sunlit tops (#FFF8E6 / #FAF2DF) over soft periwinkle undersides (#92A4C6 / #AEBFD9, hue 217.5 deg, B > G, 0% cyan_teal)
    c_r85_shd_deep = np.array([0.573, 0.643, 0.776], dtype=np.float32)  # #92A4C6 Round 168 soft periwinkle cumulus underside (hue 219.2 deg, B > G)
    c_r85_halftone = np.array([0.682, 0.749, 0.851], dtype=np.float32)  # #AEBFD9 Round 168 airy periwinkle halftone bridge (hue 216.3 deg)
    c_r85_cream    = np.array([0.980, 0.949, 0.875], dtype=np.float32)  # #FAF2DF Round 168 fuller warm-cream sunlit cumulus body
    c_r85_rim      = np.array([1.000, 0.973, 0.902], dtype=np.float32)  # #FFF8E6 Round 168 luminous warm-cream sunlit cumulus crown

    sky_only_mask = np.clip((ry_2d + 12.0 * s - yy) / max(8.0 * s, 1.0), 0.0, 1.0).astype(np.float32)
    aa_c = max(0.54, min(0.72, 0.65 * s))

    # Cloud 1 (Round 126..168): Fuller multi-lobed upper-left gouache cumulus cluster with enriched warm-cream crown puffs & soft periwinkle underside
    ul_cumulus_lobes = [
        (( 12.0 * s + cloud_dx),  34.0 * s, 114.0 * s, 60.0 * s, math.radians(-10.0), +0.32),
        (( 86.0 * s + cloud_dx),  17.0 * s, 132.0 * s, 66.0 * s, math.radians( -4.0), +0.39),
        ((152.0 * s + cloud_dx),  23.0 * s, 102.0 * s, 54.0 * s, math.radians( +2.0), +0.37),
        ((212.0 * s + cloud_dx),  41.0 * s, 112.0 * s, 56.0 * s, math.radians( +6.0), +0.30),
        ((268.0 * s + cloud_dx),  64.0 * s,  88.0 * s, 42.0 * s, math.radians(+10.0), +0.18),
        ((124.0 * s + cloud_dx),  13.0 * s,  80.0 * s, 48.0 * s, math.radians( -2.0), +0.40),
        (( 88.0 * s + cloud_dx),  86.0 * s, 128.0 * s, 32.0 * s, math.radians( -1.0), -0.26),
        ((196.0 * s + cloud_dx),  88.0 * s, 116.0 * s, 30.0 * s, math.radians( +1.0), -0.26),
    ]
    _se_cloud.draw_sculpted_gouache_cumulus_mass(
        canvas,
        ul_cumulus_lobes,
        sun_dir=(-0.56, -0.83),
        c_shadow_deep=c_r85_shd_deep,
        c_halftone=c_r85_halftone,
        c_body_cream=c_r85_cream,
        c_rim_ivory=c_r85_rim,
        aa_px=aa_c,
        alpha=0.96,
        base_y=106.0 * s,
        base_slope=-0.008,
        base_undulate_px=2.6 * s,
        wisp_tails=[
            (274.0 * s + cloud_dx, 78.0 * s, 356.0 * s + cloud_dx, 74.0 * s, 8.2 * s, True, 0.70),
            (260.0 * s + cloud_dx, 93.0 * s, 342.0 * s + cloud_dx, 91.0 * s, 5.6 * s, False, 0.54),
            (226.0 * s + cloud_dx, 102.0 * s, 316.0 * s + cloud_dx, 101.0 * s, 4.8 * s, False, 0.44),
            (238.0 * s + cloud_dx, 56.0 * s, 312.0 * s + cloud_dx, 52.0 * s, 6.4 * s, True, 0.56),
        ],
        seed=85301,
        mask=sky_only_mask,
        base_tangent_dabs=True,
        shadow_facet_contrast=1.22,
        shadow_bias=0.012,
    )
    # Round 182: 5 crisp cool periwinkle-slate (#98AECB, hue 214.2 deg > 203.0 deg, 0% cyan_teal)
    # underside cloud-terrace planes along the upper-left cumulus cloud bank (x in [0.02, 0.34],
    # y in [0.02, 0.22]) contrasting warm ivory (#FAF5E6) sunlit tops, locked to cloud_dx -> 0.0 hold!
    c_r182_ul_peri  = np.array([0.596, 0.682, 0.796], dtype=np.float32)  # #98AECB crisp cool periwinkle-slate UL underside terrace
    c_r182_ul_ivory = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 warm ivory UL sunlit cloud top
    ul_luma_182 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_182 = (
        np.clip((ul_luma_182 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r182_ul_terraces = (
        (0.045, 0.148, 0.048, 0.020, 0.14, True),
        (0.108, 0.156, 0.056, 0.022, 0.15, True),
        (0.176, 0.162, 0.058, 0.022, 0.15, True),
        (0.242, 0.168, 0.054, 0.021, 0.14, True),
        (0.302, 0.174, 0.048, 0.019, 0.13, True),
        (0.092, 0.046, 0.068, 0.025, 0.13, False),
        (0.204, 0.058, 0.064, 0.024, 0.13, False),
    )
    for fx_182, fy_182, rx_182, ry_182, fa_182, is_under_182 in r182_ul_terraces:
        cx_182 = fx_182 * float(W) + cloud_dx
        cy_182 = fy_182 * float(H)
        ex_182 = (xx - cx_182) / max(rx_182 * float(W), 2.0)
        ey_182 = (yy - cy_182) / max(ry_182 * float(H), 2.0)
        f_env_182 = np.exp(-(ex_182 * ex_182 + ey_182 * ey_182)).astype(np.float32)
        w_f182 = (f_env_182 * ul_cld_gate_182 * np.float32(fa_182))[..., None]
        c_f182 = c_r182_ul_peri if is_under_182 else c_r182_ul_ivory
        canvas[:] = canvas * (1.0 - w_f182) + c_f182[None, None, :] * w_f182

    # Round 188: Sharpen the upper-left cumulus cloud bank (x in [0.02, 0.34], y in [0.02, 0.20])
    # with 4 crisp stepped warm-cream (#FAF4E2) `笔锋` sunlit top edges over soft cool periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides, locked to cloud_dx -> 0.0 hold!
    c_r188_ul_cream = np.array([0.980, 0.957, 0.886], dtype=np.float32)  # #FAF4E2 crisp stepped warm-cream UL `笔锋` top edge
    c_r188_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft cool periwinkle UL flat underside
    ul_luma_188 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_188 = (
        np.clip((ul_luma_188 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r188_ul_step_facets = (
        (0.065, 0.082, 0.048, 0.017, 0.13),
        (0.140, 0.068, 0.054, 0.018, 0.14),
        (0.218, 0.078, 0.056, 0.018, 0.13),
        (0.292, 0.104, 0.046, 0.017, 0.12),
    )
    for fx_188, fy_188, rx_188, ry_188, fa_188 in r188_ul_step_facets:
        cx_188 = fx_188 * float(W) + cloud_dx
        # Flat cool periwinkle underside facet
        cy_base_188 = float(np.clip(fy_188 + 0.054, 0.02, 0.20)) * float(H)
        ex_b188 = (xx - cx_188) / max(rx_188 * float(W), 2.0)
        ey_b188 = (yy - cy_base_188) / max(ry_188 * float(H), 2.0)
        f_base_188 = np.exp(-(ex_b188 * ex_b188 + ey_b188 * ey_b188)).astype(np.float32)
        w_b188 = (f_base_188 * ul_cld_gate_188 * np.float32(fa_188))[..., None]
        canvas[:] = canvas * (1.0 - w_b188) + c_r188_ul_peri[None, None, :] * w_b188
        # Crisp stepped warm-cream `笔锋` sunlit top edge
        cy_top_188 = float(np.clip(fy_188 - 0.016, 0.02, 0.20)) * float(H)
        ex_t188 = (xx - (cx_188 - 2.6 * s)) / max(rx_188 * 0.92 * float(W), 2.0)
        ey_t188 = (yy - cy_top_188) / max(ry_188 * 0.88 * float(H), 2.0)
        f_top_188 = np.exp(-(ex_t188 * ex_t188 + ey_t188 * ey_t188)).astype(np.float32)
        w_t188 = (f_top_188 * ul_cld_gate_188 * np.float32(fa_188 * 1.06))[..., None]
        canvas[:] = canvas * (1.0 - w_t188) + c_r188_ul_cream[None, None, :] * w_t188

    # Round 192: Refine the upper-left / mid-left cerulean sky-to-cloud `笔锋` transition
    # (x in [0.04, 0.44], y in [0.04, 0.22]) with 5 bold flat-bristle cream-ivory (#FAF6EA) and
    # cool slate-periwinkle (#96A9C6, hue 216.3 deg > 203.0 deg, 0% cyan_teal) volumetric
    # cloud-edge facets, locked to cloud_dx -> exact 0.0 hold stillness!
    c_r192_cld_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA flat-bristle cream-ivory cloud-edge facet
    c_r192_cld_peri  = np.array([0.588, 0.663, 0.776], dtype=np.float32)  # #96A9C6 cool slate-periwinkle volumetric cloud-edge facet
    ul_luma_192 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_192 = (
        np.clip((ul_luma_192 - np.float32(0.67)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r192_ul_ml_facets = (
        (0.072, 0.078, 0.046, 0.017, 0.12),
        (0.156, 0.068, 0.052, 0.018, 0.13),
        (0.244, 0.084, 0.052, 0.018, 0.12),
        (0.326, 0.118, 0.048, 0.017, 0.12),
        (0.402, 0.138, 0.046, 0.016, 0.11),
    )
    for fx_192, fy_192, rx_192, ry_192, fa_192 in r192_ul_ml_facets:
        cx_192 = fx_192 * float(W) + cloud_dx
        # Cool slate-periwinkle volumetric lower cloud-edge facet
        cy_base_192 = float(np.clip(fy_192 + 0.046, 0.04, 0.22)) * float(H)
        ex_b192 = (xx - cx_192) / max(rx_192 * float(W), 2.0)
        ey_b192 = (yy - cy_base_192) / max(ry_192 * float(H), 2.0)
        f_base_192 = np.exp(-(ex_b192 * ex_b192 + ey_b192 * ey_b192)).astype(np.float32)
        w_b192 = (f_base_192 * ul_cld_gate_192 * np.float32(fa_192))[..., None]
        canvas[:] = canvas * (1.0 - w_b192) + c_r192_cld_peri[None, None, :] * w_b192
        # Bold flat-bristle cream-ivory `笔锋` sunlit top-edge facet
        cy_top_192 = float(np.clip(fy_192 - 0.015, 0.04, 0.22)) * float(H)
        ex_t192 = (xx - (cx_192 - 2.4 * s)) / max(rx_192 * 0.90 * float(W), 2.0)
        ey_t192 = (yy - cy_top_192) / max(ry_192 * 0.86 * float(H), 2.0)
        f_top_192 = np.exp(-(ex_t192 * ex_t192 + ey_t192 * ey_t192)).astype(np.float32)
        w_t192 = (f_top_192 * ul_cld_gate_192 * np.float32(fa_192 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t192) + c_r192_cld_ivory[None, None, :] * w_t192

    # Round 196: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & gated strictly inside UL cloud pixels -> exact 0.0 hold!)
    c_r196_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` cloud top rim
    c_r196_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_196 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_196 = (
        np.clip((ul_luma_196 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r196_ul_bifeng_facets = (
        (0.056, 0.086, 0.046, 0.017, 0.12),
        (0.126, 0.070, 0.052, 0.018, 0.13),
        (0.198, 0.074, 0.054, 0.018, 0.13),
        (0.268, 0.092, 0.050, 0.017, 0.12),
        (0.332, 0.118, 0.046, 0.016, 0.11),
    )
    for fx_196, fy_196, rx_196, ry_196, fa_196 in r196_ul_bifeng_facets:
        cx_196 = fx_196 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_196 = float(np.clip(fy_196 + 0.048, 0.04, 0.22)) * float(H)
        ex_b196 = (xx - cx_196) / max(rx_196 * float(W), 2.0)
        ey_b196 = (yy - cy_base_196) / max(ry_196 * float(H), 2.0)
        f_base_196 = np.exp(-(ex_b196 * ex_b196 + ey_b196 * ey_b196)).astype(np.float32)
        w_b196 = (f_base_196 * ul_cld_gate_196 * np.float32(fa_196))[..., None]
        canvas[:] = canvas * (1.0 - w_b196) + c_r196_ul_peri[None, None, :] * w_b196
        # Crisp warm-cream calligraphic `笔锋` top rim directly above
        cy_top_196 = float(np.clip(fy_196 - 0.015, 0.04, 0.22)) * float(H)
        ex_t196 = (xx - (cx_196 - 2.5 * s)) / max(rx_196 * 0.90 * float(W), 2.0)
        ey_t196 = (yy - cy_top_196) / max(ry_196 * 0.86 * float(H), 2.0)
        f_top_196 = np.exp(-(ex_t196 * ex_t196 + ey_t196 * ey_t196)).astype(np.float32)
        w_t196 = (f_top_196 * ul_cld_gate_196 * np.float32(fa_196 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t196) + c_r196_ul_cream[None, None, :] * w_t196

    # Round 198: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` top rims contrasting 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & gated strictly inside UL cloud pixels -> exact 0.0 hold!)
    c_r198_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` cloud top rim
    c_r198_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_198 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_198 = (
        np.clip((ul_luma_198 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r198_ul_bifeng_facets = (
        (0.068, 0.080, 0.045, 0.016, 0.11),
        (0.138, 0.066, 0.050, 0.017, 0.12),
        (0.208, 0.070, 0.052, 0.017, 0.12),
        (0.278, 0.088, 0.048, 0.016, 0.11),
        (0.340, 0.114, 0.044, 0.015, 0.10),
    )
    for fx_198, fy_198, rx_198, ry_198, fa_198 in r198_ul_bifeng_facets:
        cx_198 = fx_198 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_198 = float(np.clip(fy_198 + 0.046, 0.04, 0.22)) * float(H)
        ex_b198 = (xx - cx_198) / max(rx_198 * float(W), 2.0)
        ey_b198 = (yy - cy_base_198) / max(ry_198 * float(H), 2.0)
        f_base_198 = np.exp(-(ex_b198 * ex_b198 + ey_b198 * ey_b198)).astype(np.float32)
        w_b198 = (f_base_198 * ul_cld_gate_198 * np.float32(fa_198))[..., None]
        canvas[:] = canvas * (1.0 - w_b198) + c_r198_ul_peri[None, None, :] * w_b198
        # Crisp warm-cream calligraphic `笔锋` top rim directly above
        cy_top_198 = float(np.clip(fy_198 - 0.014, 0.04, 0.22)) * float(H)
        ex_t198 = (xx - (cx_198 - 2.4 * s)) / max(rx_198 * 0.90 * float(W), 2.0)
        ey_t198 = (yy - cy_top_198) / max(ry_198 * 0.86 * float(H), 2.0)
        f_top_198 = np.exp(-(ex_t198 * ex_t198 + ey_t198 * ey_t198)).astype(np.float32)
        w_t198 = (f_top_198 * ul_cld_gate_198 * np.float32(fa_198 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t198) + c_r198_ul_cream[None, None, :] * w_t198

    # Round 202: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & gated strictly inside UL cloud pixels -> exact 0.0 hold!)
    c_r202_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r202_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_202 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_202 = (
        np.clip((ul_luma_202 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r202_ul_bifeng_facets = (
        (0.064, 0.082, 0.046, 0.016, 0.105),
        (0.134, 0.068, 0.051, 0.017, 0.115),
        (0.204, 0.072, 0.052, 0.017, 0.115),
        (0.274, 0.090, 0.048, 0.016, 0.105),
        (0.336, 0.116, 0.044, 0.015, 0.095),
    )
    for fx_202, fy_202, rx_202, ry_202, fa_202 in r202_ul_bifeng_facets:
        cx_202 = fx_202 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_202 = float(np.clip(fy_202 + 0.046, 0.04, 0.22)) * float(H)
        ex_b202 = (xx - cx_202) / max(rx_202 * float(W), 2.0)
        ey_b202 = (yy - cy_base_202) / max(ry_202 * float(H), 2.0)
        f_base_202 = np.exp(-(ex_b202 * ex_b202 + ey_b202 * ey_b202)).astype(np.float32)
        w_b202 = (f_base_202 * ul_cld_gate_202 * np.float32(fa_202))[..., None]
        canvas[:] = canvas * (1.0 - w_b202) + c_r202_ul_peri[None, None, :] * w_b202
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_202 = float(np.clip(fy_202 - 0.014, 0.04, 0.22)) * float(H)
        ex_t202 = (xx - (cx_202 - 2.4 * s)) / max(rx_202 * 0.90 * float(W), 2.0)
        ey_t202 = (yy - cy_top_202) / max(ry_202 * 0.86 * float(H), 2.0)
        f_top_202 = np.exp(-(ex_t202 * ex_t202 + ey_t202 * ey_t202)).astype(np.float32)
        w_t202 = (f_top_202 * ul_cld_gate_202 * np.float32(fa_202 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t202) + c_r202_ul_cream[None, None, :] * w_t202

    # Round 206: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & gated strictly inside UL cloud pixels -> exact 0.0 hold!)
    c_r206_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r206_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_206 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_206 = (
        np.clip((ul_luma_206 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r206_ul_bifeng_facets = (
        (0.060, 0.084, 0.046, 0.016, 0.105),
        (0.130, 0.066, 0.051, 0.017, 0.115),
        (0.200, 0.070, 0.052, 0.017, 0.115),
        (0.270, 0.088, 0.048, 0.016, 0.105),
        (0.332, 0.114, 0.044, 0.015, 0.095),
    )
    for fx_206, fy_206, rx_206, ry_206, fa_206 in r206_ul_bifeng_facets:
        cx_206 = fx_206 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_206 = float(np.clip(fy_206 + 0.046, 0.04, 0.22)) * float(H)
        ex_b206 = (xx - cx_206) / max(rx_206 * float(W), 2.0)
        ey_b206 = (yy - cy_base_206) / max(ry_206 * float(H), 2.0)
        f_base_206 = np.exp(-(ex_b206 * ex_b206 + ey_b206 * ey_b206)).astype(np.float32)
        w_b206 = (f_base_206 * ul_cld_gate_206 * np.float32(fa_206))[..., None]
        canvas[:] = canvas * (1.0 - w_b206) + c_r206_ul_peri[None, None, :] * w_b206
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_206 = float(np.clip(fy_206 - 0.014, 0.04, 0.22)) * float(H)
        ex_t206 = (xx - (cx_206 - 2.4 * s)) / max(rx_206 * 0.90 * float(W), 2.0)
        ey_t206 = (yy - cy_top_206) / max(ry_206 * 0.86 * float(H), 2.0)
        f_top_206 = np.exp(-(ex_t206 * ex_t206 + ey_t206 * ey_t206)).astype(np.float32)
        w_t206 = (f_top_206 * ul_cld_gate_206 * np.float32(fa_206 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t206) + c_r206_ul_cream[None, None, :] * w_t206

    # Round 210: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r210_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r210_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_210 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_210 = (
        np.clip((ul_luma_210 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r210_ul_bifeng_facets = (
        (0.064, 0.086, 0.047, 0.016, 0.095),
        (0.134, 0.068, 0.052, 0.017, 0.105),
        (0.204, 0.072, 0.053, 0.017, 0.105),
        (0.274, 0.090, 0.049, 0.016, 0.095),
        (0.336, 0.116, 0.045, 0.015, 0.088),
    )
    for fx_210, fy_210, rx_210, ry_210, fa_210 in r210_ul_bifeng_facets:
        cx_210 = fx_210 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_210 = float(np.clip(fy_210 + 0.046, 0.04, 0.22)) * float(H)
        ex_b210 = (xx - cx_210) / max(rx_210 * float(W), 2.0)
        ey_b210 = (yy - cy_base_210) / max(ry_210 * float(H), 2.0)
        f_base_210 = np.exp(-(ex_b210 * ex_b210 + ey_b210 * ey_b210)).astype(np.float32)
        w_b210 = (f_base_210 * ul_cld_gate_210 * np.float32(fa_210))[..., None]
        canvas[:] = canvas * (1.0 - w_b210) + c_r210_ul_peri[None, None, :] * w_b210
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_210 = float(np.clip(fy_210 - 0.014, 0.04, 0.22)) * float(H)
        ex_t210 = (xx - (cx_210 - 2.4 * s)) / max(rx_210 * 0.90 * float(W), 2.0)
        ey_t210 = (yy - cy_top_210) / max(ry_210 * 0.86 * float(H), 2.0)
        f_top_210 = np.exp(-(ex_t210 * ex_t210 + ey_t210 * ey_t210)).astype(np.float32)
        w_t210 = (f_top_210 * ul_cld_gate_210 * np.float32(fa_210 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t210) + c_r210_ul_cream[None, None, :] * w_t210

    # Round 214: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r214_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r214_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_214 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_214 = (
        np.clip((ul_luma_214 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r214_ul_bifeng_facets = (
        (0.068, 0.084, 0.047, 0.016, 0.095),
        (0.138, 0.066, 0.052, 0.017, 0.105),
        (0.208, 0.070, 0.053, 0.017, 0.105),
        (0.278, 0.088, 0.049, 0.016, 0.095),
        (0.338, 0.114, 0.045, 0.015, 0.088),
    )
    for fx_214, fy_214, rx_214, ry_214, fa_214 in r214_ul_bifeng_facets:
        cx_214 = fx_214 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_214 = float(np.clip(fy_214 + 0.046, 0.04, 0.22)) * float(H)
        ex_b214 = (xx - cx_214) / max(rx_214 * float(W), 2.0)
        ey_b214 = (yy - cy_base_214) / max(ry_214 * float(H), 2.0)
        f_base_214 = np.exp(-(ex_b214 * ex_b214 + ey_b214 * ey_b214)).astype(np.float32)
        w_b214 = (f_base_214 * ul_cld_gate_214 * np.float32(fa_214))[..., None]
        canvas[:] = canvas * (1.0 - w_b214) + c_r214_ul_peri[None, None, :] * w_b214
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_214 = float(np.clip(fy_214 - 0.014, 0.04, 0.22)) * float(H)
        ex_t214 = (xx - (cx_214 - 2.4 * s)) / max(rx_214 * 0.90 * float(W), 2.0)
        ey_t214 = (yy - cy_top_214) / max(ry_214 * 0.86 * float(H), 2.0)
        f_top_214 = np.exp(-(ex_t214 * ex_t214 + ey_t214 * ey_t214)).astype(np.float32)
        w_t214 = (f_top_214 * ul_cld_gate_214 * np.float32(fa_214 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_t214) + c_r214_ul_cream[None, None, :] * w_t214

    # Round 218: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r218_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r218_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_218 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_218 = (
        np.clip((ul_luma_218 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_218 = (
        np.clip((ul_luma_218 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_218 = (
        ul_cld_gate_218
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r218_ul_bifeng_facets = (
        (0.072, 0.086, 0.070, 0.020, 0.048),
        (0.142, 0.070, 0.076, 0.022, 0.054),
        (0.212, 0.074, 0.078, 0.022, 0.054),
        (0.282, 0.090, 0.072, 0.020, 0.048),
        (0.340, 0.114, 0.066, 0.018, 0.044),
    )
    for fx_218, fy_218, rx_218, ry_218, fa_218 in r218_ul_bifeng_facets:
        cx_218 = fx_218 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_218 = float(np.clip(fy_218 + 0.052, 0.132, 0.215)) * float(H)
        ex_b218 = (xx - cx_218) / max(rx_218 * float(W), 2.0)
        ey_b218 = (yy - cy_base_218) / max(ry_218 * float(H), 2.0)
        f_base_218 = np.exp(-(ex_b218 * ex_b218 + ey_b218 * ey_b218)).astype(np.float32)
        w_b218 = (f_base_218 * ul_under_gate_218 * np.float32(fa_218))[..., None]
        canvas[:] = canvas * (1.0 - w_b218) + c_r218_ul_peri[None, None, :] * w_b218
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_218 = float(np.clip(fy_218 - 0.016, 0.045, 0.100)) * float(H)
        ex_t218 = (xx - (cx_218 - 2.4 * s)) / max(rx_218 * 0.86 * float(W), 2.0)
        ey_t218 = (yy - cy_top_218) / max(ry_218 * 0.82 * float(H), 2.0)
        f_top_218 = np.exp(-(ex_t218 * ex_t218 + ey_t218 * ey_t218)).astype(np.float32)
        w_t218 = (f_top_218 * ul_top_gate_218 * np.float32(fa_218 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t218) + c_r218_ul_cream[None, None, :] * w_t218

    # Round 222: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r222_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r222_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_222 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_222 = (
        np.clip((ul_luma_222 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_222 = (
        np.clip((ul_luma_222 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_222 = (
        ul_cld_gate_222
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r222_ul_bifeng_facets = (
        (0.075, 0.085, 0.070, 0.020, 0.048),
        (0.145, 0.069, 0.076, 0.022, 0.054),
        (0.215, 0.073, 0.078, 0.022, 0.054),
        (0.285, 0.089, 0.072, 0.020, 0.048),
        (0.342, 0.113, 0.066, 0.018, 0.044),
    )
    for fx_222, fy_222, rx_222, ry_222, fa_222 in r222_ul_bifeng_facets:
        cx_222 = fx_222 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_222 = float(np.clip(fy_222 + 0.052, 0.132, 0.215)) * float(H)
        ex_b222 = (xx - cx_222) / max(rx_222 * float(W), 2.0)
        ey_b222 = (yy - cy_base_222) / max(ry_222 * float(H), 2.0)
        f_base_222 = np.exp(-(ex_b222 * ex_b222 + ey_b222 * ey_b222)).astype(np.float32)
        w_b222 = (f_base_222 * ul_under_gate_222 * np.float32(fa_222))[..., None]
        canvas[:] = canvas * (1.0 - w_b222) + c_r222_ul_peri[None, None, :] * w_b222
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_222 = float(np.clip(fy_222 - 0.016, 0.045, 0.100)) * float(H)
        ex_t222 = (xx - (cx_222 - 2.4 * s)) / max(rx_222 * 0.86 * float(W), 2.0)
        ey_t222 = (yy - cy_top_222) / max(ry_222 * 0.82 * float(H), 2.0)
        f_top_222 = np.exp(-(ex_t222 * ex_t222 + ey_t222 * ey_t222)).astype(np.float32)
        w_t222 = (f_top_222 * ul_top_gate_222 * np.float32(fa_222 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t222) + c_r222_ul_cream[None, None, :] * w_t222

    # Round 226: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r226_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r226_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_226 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_226 = (
        np.clip((ul_luma_226 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_226 = (
        np.clip((ul_luma_226 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_226 = (
        ul_cld_gate_226
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r226_ul_bifeng_facets = (
        (0.068, 0.083, 0.070, 0.020, 0.048),
        (0.138, 0.067, 0.076, 0.022, 0.054),
        (0.208, 0.071, 0.078, 0.022, 0.054),
        (0.278, 0.087, 0.072, 0.020, 0.048),
        (0.336, 0.111, 0.066, 0.018, 0.044),
    )
    for fx_226, fy_226, rx_226, ry_226, fa_226 in r226_ul_bifeng_facets:
        cx_226 = fx_226 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_226 = float(np.clip(fy_226 + 0.052, 0.132, 0.215)) * float(H)
        ex_b226 = (xx - cx_226) / max(rx_226 * float(W), 2.0)
        ey_b226 = (yy - cy_base_226) / max(ry_226 * float(H), 2.0)
        f_base_226 = np.exp(-(ex_b226 * ex_b226 + ey_b226 * ey_b226)).astype(np.float32)
        w_b226 = (f_base_226 * ul_under_gate_226 * np.float32(fa_226))[..., None]
        canvas[:] = canvas * (1.0 - w_b226) + c_r226_ul_peri[None, None, :] * w_b226
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_226 = float(np.clip(fy_226 - 0.016, 0.045, 0.100)) * float(H)
        ex_t226 = (xx - (cx_226 - 2.4 * s)) / max(rx_226 * 0.86 * float(W), 2.0)
        ey_t226 = (yy - cy_top_226) / max(ry_226 * 0.82 * float(H), 2.0)
        f_top_226 = np.exp(-(ex_t226 * ex_t226 + ey_t226 * ey_t226)).astype(np.float32)
        w_t226 = (f_top_226 * ul_top_gate_226 * np.float32(fa_226 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t226) + c_r226_ul_cream[None, None, :] * w_t226

    # Round 230: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r230_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r230_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_230 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_230 = (
        np.clip((ul_luma_230 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_230 = (
        np.clip((ul_luma_230 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_230 = (
        ul_cld_gate_230
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r230_ul_bifeng_facets = (
        (0.070, 0.084, 0.070, 0.020, 0.048),
        (0.140, 0.068, 0.076, 0.022, 0.054),
        (0.210, 0.072, 0.078, 0.022, 0.054),
        (0.280, 0.088, 0.072, 0.020, 0.048),
        (0.338, 0.112, 0.066, 0.018, 0.044),
    )
    for fx_230, fy_230, rx_230, ry_230, fa_230 in r230_ul_bifeng_facets:
        cx_230 = fx_230 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_230 = float(np.clip(fy_230 + 0.052, 0.132, 0.215)) * float(H)
        ex_b230 = (xx - cx_230) / max(rx_230 * float(W), 2.0)
        ey_b230 = (yy - cy_base_230) / max(ry_230 * float(H), 2.0)
        f_base_230 = np.exp(-(ex_b230 * ex_b230 + ey_b230 * ey_b230)).astype(np.float32)
        w_b230 = (f_base_230 * ul_under_gate_230 * np.float32(fa_230))[..., None]
        canvas[:] = canvas * (1.0 - w_b230) + c_r230_ul_peri[None, None, :] * w_b230
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_230 = float(np.clip(fy_230 - 0.016, 0.045, 0.100)) * float(H)
        ex_t230 = (xx - (cx_230 - 2.4 * s)) / max(rx_230 * 0.86 * float(W), 2.0)
        ey_t230 = (yy - cy_top_230) / max(ry_230 * 0.82 * float(H), 2.0)
        f_top_230 = np.exp(-(ex_t230 * ex_t230 + ey_t230 * ey_t230)).astype(np.float32)
        w_t230 = (f_top_230 * ul_top_gate_230 * np.float32(fa_230 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t230) + c_r230_ul_cream[None, None, :] * w_t230

    # Round 234: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r234_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r234_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_234 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_234 = (
        np.clip((ul_luma_234 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_234 = (
        np.clip((ul_luma_234 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_234 = (
        ul_cld_gate_234
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r234_ul_bifeng_facets = (
        (0.068, 0.082, 0.070, 0.020, 0.048),
        (0.138, 0.066, 0.076, 0.022, 0.054),
        (0.208, 0.070, 0.078, 0.022, 0.054),
        (0.278, 0.086, 0.072, 0.020, 0.048),
        (0.336, 0.110, 0.066, 0.018, 0.044),
    )
    for fx_234, fy_234, rx_234, ry_234, fa_234 in r234_ul_bifeng_facets:
        cx_234 = fx_234 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_234 = float(np.clip(fy_234 + 0.052, 0.132, 0.215)) * float(H)
        ex_b234 = (xx - cx_234) / max(rx_234 * float(W), 2.0)
        ey_b234 = (yy - cy_base_234) / max(ry_234 * float(H), 2.0)
        f_base_234 = np.exp(-(ex_b234 * ex_b234 + ey_b234 * ey_b234)).astype(np.float32)
        w_b234 = (f_base_234 * ul_under_gate_234 * np.float32(fa_234))[..., None]
        canvas[:] = canvas * (1.0 - w_b234) + c_r234_ul_peri[None, None, :] * w_b234
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_234 = float(np.clip(fy_234 - 0.016, 0.045, 0.100)) * float(H)
        ex_t234 = (xx - (cx_234 - 2.4 * s)) / max(rx_234 * 0.86 * float(W), 2.0)
        ey_t234 = (yy - cy_top_234) / max(ry_234 * 0.82 * float(H), 2.0)
        f_top_234 = np.exp(-(ex_t234 * ex_t234 + ey_t234 * ey_t234)).astype(np.float32)
        w_t234 = (f_top_234 * ul_top_gate_234 * np.float32(fa_234 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t234) + c_r234_ul_cream[None, None, :] * w_t234

    # Round 238: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r238_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r238_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_238 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_238 = (
        np.clip((ul_luma_238 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_238 = (
        np.clip((ul_luma_238 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_238 = (
        ul_cld_gate_238
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r238_ul_bifeng_facets = (
        (0.066, 0.081, 0.070, 0.020, 0.048),
        (0.136, 0.065, 0.076, 0.022, 0.054),
        (0.206, 0.069, 0.078, 0.022, 0.054),
        (0.276, 0.085, 0.072, 0.020, 0.048),
        (0.334, 0.109, 0.066, 0.018, 0.044),
    )
    for fx_238, fy_238, rx_238, ry_238, fa_238 in r238_ul_bifeng_facets:
        cx_238 = fx_238 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_238 = float(np.clip(fy_238 + 0.052, 0.132, 0.215)) * float(H)
        ex_b238 = (xx - cx_238) / max(rx_238 * float(W), 2.0)
        ey_b238 = (yy - cy_base_238) / max(ry_238 * float(H), 2.0)
        f_base_238 = np.exp(-(ex_b238 * ex_b238 + ey_b238 * ey_b238)).astype(np.float32)
        w_b238 = (f_base_238 * ul_under_gate_238 * np.float32(fa_238))[..., None]
        canvas[:] = canvas * (1.0 - w_b238) + c_r238_ul_peri[None, None, :] * w_b238
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_238 = float(np.clip(fy_238 - 0.016, 0.045, 0.100)) * float(H)
        ex_t238 = (xx - (cx_238 - 2.4 * s)) / max(rx_238 * 0.86 * float(W), 2.0)
        ey_t238 = (yy - cy_top_238) / max(ry_238 * 0.82 * float(H), 2.0)
        f_top_238 = np.exp(-(ex_t238 * ex_t238 + ey_t238 * ey_t238)).astype(np.float32)
        w_t238 = (f_top_238 * ul_top_gate_238 * np.float32(fa_238 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t238) + c_r238_ul_cream[None, None, :] * w_t238

    # Round 242: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r242_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r242_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_242 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_242 = (
        np.clip((ul_luma_242 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_242 = (
        np.clip((ul_luma_242 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_242 = (
        ul_cld_gate_242
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r242_ul_bifeng_facets = (
        (0.068, 0.080, 0.070, 0.020, 0.048),
        (0.138, 0.064, 0.076, 0.022, 0.054),
        (0.208, 0.068, 0.078, 0.022, 0.054),
        (0.278, 0.084, 0.072, 0.020, 0.048),
        (0.336, 0.108, 0.066, 0.018, 0.044),
    )
    for fx_242, fy_242, rx_242, ry_242, fa_242 in r242_ul_bifeng_facets:
        cx_242 = fx_242 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_242 = float(np.clip(fy_242 + 0.052, 0.132, 0.215)) * float(H)
        ex_b242 = (xx - cx_242) / max(rx_242 * float(W), 2.0)
        ey_b242 = (yy - cy_base_242) / max(ry_242 * float(H), 2.0)
        f_base_242 = np.exp(-(ex_b242 * ex_b242 + ey_b242 * ey_b242)).astype(np.float32)
        w_b242 = (f_base_242 * ul_under_gate_242 * np.float32(fa_242))[..., None]
        canvas[:] = canvas * (1.0 - w_b242) + c_r242_ul_peri[None, None, :] * w_b242
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_242 = float(np.clip(fy_242 - 0.016, 0.045, 0.100)) * float(H)
        ex_t242 = (xx - (cx_242 - 2.4 * s)) / max(rx_242 * 0.86 * float(W), 2.0)
        ey_t242 = (yy - cy_top_242) / max(ry_242 * 0.82 * float(H), 2.0)
        f_top_242 = np.exp(-(ex_t242 * ex_t242 + ey_t242 * ey_t242)).astype(np.float32)
        w_t242 = (f_top_242 * ul_top_gate_242 * np.float32(fa_242 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t242) + c_r242_ul_cream[None, None, :] * w_t242

    # Round 246: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r246_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r246_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_246 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_246 = (
        np.clip((ul_luma_246 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_246 = (
        np.clip((ul_luma_246 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_246 = (
        ul_cld_gate_246
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r246_ul_bifeng_facets = (
        (0.070, 0.081, 0.070, 0.020, 0.048),
        (0.140, 0.065, 0.076, 0.022, 0.054),
        (0.210, 0.069, 0.078, 0.022, 0.054),
        (0.280, 0.085, 0.072, 0.020, 0.048),
        (0.338, 0.109, 0.066, 0.018, 0.044),
    )
    for fx_246, fy_246, rx_246, ry_246, fa_246 in r246_ul_bifeng_facets:
        cx_246 = fx_246 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_246 = float(np.clip(fy_246 + 0.052, 0.132, 0.215)) * float(H)
        ex_b246 = (xx - cx_246) / max(rx_246 * float(W), 2.0)
        ey_b246 = (yy - cy_base_246) / max(ry_246 * float(H), 2.0)
        f_base_246 = np.exp(-(ex_b246 * ex_b246 + ey_b246 * ey_b246)).astype(np.float32)
        w_b246 = (f_base_246 * ul_under_gate_246 * np.float32(fa_246))[..., None]
        canvas[:] = canvas * (1.0 - w_b246) + c_r246_ul_peri[None, None, :] * w_b246
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_246 = float(np.clip(fy_246 - 0.016, 0.045, 0.100)) * float(H)
        ex_t246 = (xx - (cx_246 - 2.4 * s)) / max(rx_246 * 0.86 * float(W), 2.0)
        ey_t246 = (yy - cy_top_246) / max(ry_246 * 0.82 * float(H), 2.0)
        f_top_246 = np.exp(-(ex_t246 * ex_t246 + ey_t246 * ey_t246)).astype(np.float32)
        w_t246 = (f_top_246 * ul_top_gate_246 * np.float32(fa_246 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t246) + c_r246_ul_cream[None, None, :] * w_t246

    # Round 250: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r250_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r250_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_250 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_250 = (
        np.clip((ul_luma_250 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_250 = (
        np.clip((ul_luma_250 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_250 = (
        ul_cld_gate_250
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r250_ul_bifeng_facets = (
        (0.068, 0.080, 0.071, 0.020, 0.048),
        (0.138, 0.064, 0.077, 0.022, 0.054),
        (0.208, 0.068, 0.078, 0.022, 0.054),
        (0.278, 0.084, 0.072, 0.020, 0.048),
        (0.336, 0.108, 0.066, 0.018, 0.044),
    )
    for fx_250, fy_250, rx_250, ry_250, fa_250 in r250_ul_bifeng_facets:
        cx_250 = fx_250 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_250 = float(np.clip(fy_250 + 0.052, 0.132, 0.215)) * float(H)
        ex_b250 = (xx - cx_250) / max(rx_250 * float(W), 2.0)
        ey_b250 = (yy - cy_base_250) / max(ry_250 * float(H), 2.0)
        f_base_250 = np.exp(-(ex_b250 * ex_b250 + ey_b250 * ey_b250)).astype(np.float32)
        w_b250 = (f_base_250 * ul_under_gate_250 * np.float32(fa_250))[..., None]
        canvas[:] = canvas * (1.0 - w_b250) + c_r250_ul_peri[None, None, :] * w_b250
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_250 = float(np.clip(fy_250 - 0.016, 0.045, 0.100)) * float(H)
        ex_t250 = (xx - (cx_250 - 2.4 * s)) / max(rx_250 * 0.86 * float(W), 2.0)
        ey_t250 = (yy - cy_top_250) / max(ry_250 * 0.82 * float(H), 2.0)
        f_top_250 = np.exp(-(ex_t250 * ex_t250 + ey_t250 * ey_t250)).astype(np.float32)
        w_t250 = (f_top_250 * ul_top_gate_250 * np.float32(fa_250 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t250) + c_r250_ul_cream[None, None, :] * w_t250

    # Round 254: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r254_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r254_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_254 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_254 = (
        np.clip((ul_luma_254 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_254 = (
        np.clip((ul_luma_254 - np.float32(0.775)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_254 = (
        ul_cld_gate_254
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r254_ul_bifeng_facets = (
        (0.066, 0.079, 0.071, 0.020, 0.048),
        (0.136, 0.063, 0.077, 0.022, 0.054),
        (0.206, 0.067, 0.078, 0.022, 0.054),
        (0.276, 0.083, 0.072, 0.020, 0.048),
        (0.334, 0.107, 0.066, 0.018, 0.044),
    )
    for fx_254, fy_254, rx_254, ry_254, fa_254 in r254_ul_bifeng_facets:
        cx_254 = fx_254 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_254 = float(np.clip(fy_254 + 0.052, 0.132, 0.215)) * float(H)
        ex_b254 = (xx - cx_254) / max(rx_254 * float(W), 2.0)
        ey_b254 = (yy - cy_base_254) / max(ry_254 * float(H), 2.0)
        f_base_254 = np.exp(-(ex_b254 * ex_b254 + ey_b254 * ey_b254)).astype(np.float32)
        w_b254 = (f_base_254 * ul_under_gate_254 * np.float32(fa_254))[..., None]
        canvas[:] = canvas * (1.0 - w_b254) + c_r254_ul_peri[None, None, :] * w_b254
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_254 = float(np.clip(fy_254 - 0.016, 0.045, 0.100)) * float(H)
        ex_t254 = (xx - (cx_254 - 2.4 * s)) / max(rx_254 * 0.86 * float(W), 2.0)
        ey_t254 = (yy - cy_top_254) / max(ry_254 * 0.82 * float(H), 2.0)
        f_top_254 = np.exp(-(ex_t254 * ex_t254 + ey_t254 * ey_t254)).astype(np.float32)
        w_t254 = (f_top_254 * ul_top_gate_254 * np.float32(fa_254 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t254) + c_r254_ul_cream[None, None, :] * w_t254

    # Round 258: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r258_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r258_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_258 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_258 = (
        np.clip((ul_luma_258 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_258 = (
        np.clip((ul_luma_258 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_258 = (
        ul_cld_gate_258
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r258_ul_bifeng_facets = (
        (0.072, 0.081, 0.070, 0.020, 0.048),
        (0.142, 0.065, 0.076, 0.022, 0.054),
        (0.212, 0.069, 0.077, 0.022, 0.054),
        (0.282, 0.085, 0.071, 0.020, 0.048),
        (0.338, 0.109, 0.065, 0.018, 0.044),
    )
    for fx_258, fy_258, rx_258, ry_258, fa_258 in r258_ul_bifeng_facets:
        cx_258 = fx_258 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_258 = float(np.clip(fy_258 + 0.052, 0.132, 0.215)) * float(H)
        ex_b258 = (xx - cx_258) / max(rx_258 * float(W), 2.0)
        ey_b258 = (yy - cy_base_258) / max(ry_258 * float(H), 2.0)
        f_base_258 = np.exp(-(ex_b258 * ex_b258 + ey_b258 * ey_b258)).astype(np.float32)
        w_b258 = (f_base_258 * ul_under_gate_258 * np.float32(fa_258))[..., None]
        canvas[:] = canvas * (1.0 - w_b258) + c_r258_ul_peri[None, None, :] * w_b258
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_258 = float(np.clip(fy_258 - 0.016, 0.045, 0.100)) * float(H)
        ex_t258 = (xx - (cx_258 - 2.4 * s)) / max(rx_258 * 0.86 * float(W), 2.0)
        ey_t258 = (yy - cy_top_258) / max(ry_258 * 0.82 * float(H), 2.0)
        f_top_258 = np.exp(-(ex_t258 * ex_t258 + ey_t258 * ey_t258)).astype(np.float32)
        w_t258 = (f_top_258 * ul_top_gate_258 * np.float32(fa_258 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t258) + c_r258_ul_cream[None, None, :] * w_t258

    # Round 262: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r262_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r262_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_262 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_262 = (
        np.clip((ul_luma_262 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_262 = (
        np.clip((ul_luma_262 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_262 = (
        ul_cld_gate_262
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r262_ul_bifeng_facets = (
        (0.068, 0.080, 0.070, 0.020, 0.044),
        (0.138, 0.064, 0.076, 0.022, 0.050),
        (0.208, 0.068, 0.077, 0.022, 0.050),
        (0.278, 0.084, 0.071, 0.020, 0.044),
        (0.334, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_262, fy_262, rx_262, ry_262, fa_262 in r262_ul_bifeng_facets:
        cx_262 = fx_262 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_262 = float(np.clip(fy_262 + 0.052, 0.132, 0.215)) * float(H)
        ex_b262 = (xx - cx_262) / max(rx_262 * float(W), 2.0)
        ey_b262 = (yy - cy_base_262) / max(ry_262 * float(H), 2.0)
        f_base_262 = np.exp(-(ex_b262 * ex_b262 + ey_b262 * ey_b262)).astype(np.float32)
        w_b262 = (f_base_262 * ul_under_gate_262 * np.float32(fa_262))[..., None]
        canvas[:] = canvas * (1.0 - w_b262) + c_r262_ul_peri[None, None, :] * w_b262
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_262 = float(np.clip(fy_262 - 0.016, 0.045, 0.100)) * float(H)
        ex_t262 = (xx - (cx_262 - 2.4 * s)) / max(rx_262 * 0.86 * float(W), 2.0)
        ey_t262 = (yy - cy_top_262) / max(ry_262 * 0.82 * float(H), 2.0)
        f_top_262 = np.exp(-(ex_t262 * ex_t262 + ey_t262 * ey_t262)).astype(np.float32)
        w_t262 = (f_top_262 * ul_top_gate_262 * np.float32(fa_262 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t262) + c_r262_ul_cream[None, None, :] * w_t262

    # Round 266: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r266_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r266_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_266 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_266 = (
        np.clip((ul_luma_266 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_266 = (
        np.clip((ul_luma_266 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_266 = (
        ul_cld_gate_266
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r266_ul_bifeng_facets = (
        (0.070, 0.079, 0.070, 0.020, 0.044),
        (0.140, 0.063, 0.076, 0.022, 0.050),
        (0.210, 0.067, 0.077, 0.022, 0.050),
        (0.280, 0.083, 0.071, 0.020, 0.044),
        (0.336, 0.107, 0.065, 0.018, 0.040),
    )
    for fx_266, fy_266, rx_266, ry_266, fa_266 in r266_ul_bifeng_facets:
        cx_266 = fx_266 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_266 = float(np.clip(fy_266 + 0.052, 0.132, 0.215)) * float(H)
        ex_b266 = (xx - cx_266) / max(rx_266 * float(W), 2.0)
        ey_b266 = (yy - cy_base_266) / max(ry_266 * float(H), 2.0)
        f_base_266 = np.exp(-(ex_b266 * ex_b266 + ey_b266 * ey_b266)).astype(np.float32)
        w_b266 = (f_base_266 * ul_under_gate_266 * np.float32(fa_266))[..., None]
        canvas[:] = canvas * (1.0 - w_b266) + c_r266_ul_peri[None, None, :] * w_b266
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_266 = float(np.clip(fy_266 - 0.016, 0.045, 0.100)) * float(H)
        ex_t266 = (xx - (cx_266 - 2.4 * s)) / max(rx_266 * 0.86 * float(W), 2.0)
        ey_t266 = (yy - cy_top_266) / max(ry_266 * 0.82 * float(H), 2.0)
        f_top_266 = np.exp(-(ex_t266 * ex_t266 + ey_t266 * ey_t266)).astype(np.float32)
        w_t266 = (f_top_266 * ul_top_gate_266 * np.float32(fa_266 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t266) + c_r266_ul_cream[None, None, :] * w_t266

    # Round 270: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r270_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r270_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_270 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_270 = (
        np.clip((ul_luma_270 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_270 = (
        np.clip((ul_luma_270 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_270 = (
        ul_cld_gate_270
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r270_ul_bifeng_facets = (
        (0.072, 0.080, 0.070, 0.020, 0.044),
        (0.142, 0.064, 0.076, 0.022, 0.050),
        (0.212, 0.068, 0.077, 0.022, 0.050),
        (0.282, 0.084, 0.071, 0.020, 0.044),
        (0.338, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_270, fy_270, rx_270, ry_270, fa_270 in r270_ul_bifeng_facets:
        cx_270 = fx_270 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_270 = float(np.clip(fy_270 + 0.052, 0.132, 0.215)) * float(H)
        ex_b270 = (xx - cx_270) / max(rx_270 * float(W), 2.0)
        ey_b270 = (yy - cy_base_270) / max(ry_270 * float(H), 2.0)
        f_base_270 = np.exp(-(ex_b270 * ex_b270 + ey_b270 * ey_b270)).astype(np.float32)
        w_b270 = (f_base_270 * ul_under_gate_270 * np.float32(fa_270))[..., None]
        canvas[:] = canvas * (1.0 - w_b270) + c_r270_ul_peri[None, None, :] * w_b270
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_270 = float(np.clip(fy_270 - 0.016, 0.045, 0.100)) * float(H)
        ex_t270 = (xx - (cx_270 - 2.4 * s)) / max(rx_270 * 0.86 * float(W), 2.0)
        ey_t270 = (yy - cy_top_270) / max(ry_270 * 0.82 * float(H), 2.0)
        f_top_270 = np.exp(-(ex_t270 * ex_t270 + ey_t270 * ey_t270)).astype(np.float32)
        w_t270 = (f_top_270 * ul_top_gate_270 * np.float32(fa_270 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t270) + c_r270_ul_cream[None, None, :] * w_t270

    # Round 274: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r274_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r274_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_274 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_274 = (
        np.clip((ul_luma_274 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_274 = (
        np.clip((ul_luma_274 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_274 = (
        ul_cld_gate_274
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r274_ul_bifeng_facets = (
        (0.070, 0.082, 0.070, 0.020, 0.044),
        (0.140, 0.066, 0.076, 0.022, 0.050),
        (0.210, 0.070, 0.077, 0.022, 0.050),
        (0.280, 0.086, 0.071, 0.020, 0.044),
        (0.336, 0.110, 0.065, 0.018, 0.040),
    )
    for fx_274, fy_274, rx_274, ry_274, fa_274 in r274_ul_bifeng_facets:
        cx_274 = fx_274 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_274 = float(np.clip(fy_274 + 0.052, 0.132, 0.215)) * float(H)
        ex_b274 = (xx - cx_274) / max(rx_274 * float(W), 2.0)
        ey_b274 = (yy - cy_base_274) / max(ry_274 * float(H), 2.0)
        f_base_274 = np.exp(-(ex_b274 * ex_b274 + ey_b274 * ey_b274)).astype(np.float32)
        w_b274 = (f_base_274 * ul_under_gate_274 * np.float32(fa_274))[..., None]
        canvas[:] = canvas * (1.0 - w_b274) + c_r274_ul_peri[None, None, :] * w_b274
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_274 = float(np.clip(fy_274 - 0.016, 0.045, 0.100)) * float(H)
        ex_t274 = (xx - (cx_274 - 2.4 * s)) / max(rx_274 * 0.86 * float(W), 2.0)
        ey_t274 = (yy - cy_top_274) / max(ry_274 * 0.82 * float(H), 2.0)
        f_top_274 = np.exp(-(ex_t274 * ex_t274 + ey_t274 * ey_t274)).astype(np.float32)
        w_t274 = (f_top_274 * ul_top_gate_274 * np.float32(fa_274 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t274) + c_r274_ul_cream[None, None, :] * w_t274

    # Round 278: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r278_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r278_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_278 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_278 = (
        np.clip((ul_luma_278 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_278 = (
        np.clip((ul_luma_278 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_278 = (
        ul_cld_gate_278
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r278_ul_bifeng_facets = (
        (0.072, 0.083, 0.070, 0.020, 0.044),
        (0.142, 0.067, 0.076, 0.022, 0.050),
        (0.212, 0.071, 0.077, 0.022, 0.050),
        (0.282, 0.087, 0.071, 0.020, 0.044),
        (0.338, 0.111, 0.065, 0.018, 0.040),
    )
    for fx_278, fy_278, rx_278, ry_278, fa_278 in r278_ul_bifeng_facets:
        cx_278 = fx_278 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_278 = float(np.clip(fy_278 + 0.052, 0.132, 0.215)) * float(H)
        ex_b278 = (xx - cx_278) / max(rx_278 * float(W), 2.0)
        ey_b278 = (yy - cy_base_278) / max(ry_278 * float(H), 2.0)
        f_base_278 = np.exp(-(ex_b278 * ex_b278 + ey_b278 * ey_b278)).astype(np.float32)
        w_b278 = (f_base_278 * ul_under_gate_278 * np.float32(fa_278))[..., None]
        canvas[:] = canvas * (1.0 - w_b278) + c_r278_ul_peri[None, None, :] * w_b278
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_278 = float(np.clip(fy_278 - 0.016, 0.045, 0.100)) * float(H)
        ex_t278 = (xx - (cx_278 - 2.4 * s)) / max(rx_278 * 0.86 * float(W), 2.0)
        ey_t278 = (yy - cy_top_278) / max(ry_278 * 0.82 * float(H), 2.0)
        f_top_278 = np.exp(-(ex_t278 * ex_t278 + ey_t278 * ey_t278)).astype(np.float32)
        w_t278 = (f_top_278 * ul_top_gate_278 * np.float32(fa_278 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t278) + c_r278_ul_cream[None, None, :] * w_t278

    # Round 282: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r282_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r282_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_282 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_282 = (
        np.clip((ul_luma_282 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_282 = (
        np.clip((ul_luma_282 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_282 = (
        ul_cld_gate_282
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r282_ul_bifeng_facets = (
        (0.076, 0.081, 0.070, 0.020, 0.044),
        (0.146, 0.065, 0.076, 0.022, 0.050),
        (0.216, 0.069, 0.077, 0.022, 0.050),
        (0.286, 0.085, 0.071, 0.020, 0.044),
        (0.342, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_282, fy_282, rx_282, ry_282, fa_282 in r282_ul_bifeng_facets:
        cx_282 = fx_282 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_282 = float(np.clip(fy_282 + 0.052, 0.132, 0.215)) * float(H)
        ex_b282 = (xx - cx_282) / max(rx_282 * float(W), 2.0)
        ey_b282 = (yy - cy_base_282) / max(ry_282 * float(H), 2.0)
        f_base_282 = np.exp(-(ex_b282 * ex_b282 + ey_b282 * ey_b282)).astype(np.float32)
        w_b282 = (f_base_282 * ul_under_gate_282 * np.float32(fa_282))[..., None]
        canvas[:] = canvas * (1.0 - w_b282) + c_r282_ul_peri[None, None, :] * w_b282
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_282 = float(np.clip(fy_282 - 0.016, 0.045, 0.100)) * float(H)
        ex_t282 = (xx - (cx_282 - 2.4 * s)) / max(rx_282 * 0.86 * float(W), 2.0)
        ey_t282 = (yy - cy_top_282) / max(ry_282 * 0.82 * float(H), 2.0)
        f_top_282 = np.exp(-(ex_t282 * ex_t282 + ey_t282 * ey_t282)).astype(np.float32)
        w_t282 = (f_top_282 * ul_top_gate_282 * np.float32(fa_282 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t282) + c_r282_ul_cream[None, None, :] * w_t282

    # Round 286: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r286_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r286_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_286 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_286 = (
        np.clip((ul_luma_286 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_286 = (
        np.clip((ul_luma_286 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_286 = (
        ul_cld_gate_286
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r286_ul_bifeng_facets = (
        (0.079, 0.080, 0.070, 0.020, 0.044),
        (0.149, 0.064, 0.076, 0.022, 0.050),
        (0.219, 0.068, 0.077, 0.022, 0.050),
        (0.289, 0.084, 0.071, 0.020, 0.044),
        (0.344, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_286, fy_286, rx_286, ry_286, fa_286 in r286_ul_bifeng_facets:
        cx_286 = fx_286 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_286 = float(np.clip(fy_286 + 0.052, 0.132, 0.215)) * float(H)
        ex_b286 = (xx - cx_286) / max(rx_286 * float(W), 2.0)
        ey_b286 = (yy - cy_base_286) / max(ry_286 * float(H), 2.0)
        f_base_286 = np.exp(-(ex_b286 * ex_b286 + ey_b286 * ey_b286)).astype(np.float32)
        w_b286 = (f_base_286 * ul_under_gate_286 * np.float32(fa_286))[..., None]
        canvas[:] = canvas * (1.0 - w_b286) + c_r286_ul_peri[None, None, :] * w_b286
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_286 = float(np.clip(fy_286 - 0.016, 0.045, 0.100)) * float(H)
        ex_t286 = (xx - (cx_286 - 2.4 * s)) / max(rx_286 * 0.86 * float(W), 2.0)
        ey_t286 = (yy - cy_top_286) / max(ry_286 * 0.82 * float(H), 2.0)
        f_top_286 = np.exp(-(ex_t286 * ex_t286 + ey_t286 * ey_t286)).astype(np.float32)
        w_t286 = (f_top_286 * ul_top_gate_286 * np.float32(fa_286 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t286) + c_r286_ul_cream[None, None, :] * w_t286

    # Round 290: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r290_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r290_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_290 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_290 = (
        np.clip((ul_luma_290 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_290 = (
        np.clip((ul_luma_290 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_290 = (
        ul_cld_gate_290
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r290_ul_bifeng_facets = (
        (0.081, 0.081, 0.070, 0.020, 0.044),
        (0.151, 0.065, 0.076, 0.022, 0.050),
        (0.221, 0.069, 0.077, 0.022, 0.050),
        (0.291, 0.085, 0.071, 0.020, 0.044),
        (0.346, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_290, fy_290, rx_290, ry_290, fa_290 in r290_ul_bifeng_facets:
        cx_290 = fx_290 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_290 = float(np.clip(fy_290 + 0.052, 0.132, 0.215)) * float(H)
        ex_b290 = (xx - cx_290) / max(rx_290 * float(W), 2.0)
        ey_b290 = (yy - cy_base_290) / max(ry_290 * float(H), 2.0)
        f_base_290 = np.exp(-(ex_b290 * ex_b290 + ey_b290 * ey_b290)).astype(np.float32)
        w_b290 = (f_base_290 * ul_under_gate_290 * np.float32(fa_290))[..., None]
        canvas[:] = canvas * (1.0 - w_b290) + c_r290_ul_peri[None, None, :] * w_b290
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_290 = float(np.clip(fy_290 - 0.016, 0.045, 0.100)) * float(H)
        ex_t290 = (xx - (cx_290 - 2.4 * s)) / max(rx_290 * 0.86 * float(W), 2.0)
        ey_t290 = (yy - cy_top_290) / max(ry_290 * 0.82 * float(H), 2.0)
        f_top_290 = np.exp(-(ex_t290 * ex_t290 + ey_t290 * ey_t290)).astype(np.float32)
        w_t290 = (f_top_290 * ul_top_gate_290 * np.float32(fa_290 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t290) + c_r290_ul_cream[None, None, :] * w_t290

    # Round 294: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r294_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r294_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_294 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_294 = (
        np.clip((ul_luma_294 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_294 = (
        np.clip((ul_luma_294 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_294 = (
        ul_cld_gate_294
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r294_ul_bifeng_facets = (
        (0.084, 0.080, 0.070, 0.020, 0.044),
        (0.154, 0.066, 0.076, 0.022, 0.050),
        (0.224, 0.070, 0.077, 0.022, 0.050),
        (0.294, 0.086, 0.071, 0.020, 0.044),
        (0.348, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_294, fy_294, rx_294, ry_294, fa_294 in r294_ul_bifeng_facets:
        cx_294 = fx_294 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_294 = float(np.clip(fy_294 + 0.052, 0.132, 0.215)) * float(H)
        ex_b294 = (xx - cx_294) / max(rx_294 * float(W), 2.0)
        ey_b294 = (yy - cy_base_294) / max(ry_294 * float(H), 2.0)
        f_base_294 = np.exp(-(ex_b294 * ex_b294 + ey_b294 * ey_b294)).astype(np.float32)
        w_b294 = (f_base_294 * ul_under_gate_294 * np.float32(fa_294))[..., None]
        canvas[:] = canvas * (1.0 - w_b294) + c_r294_ul_peri[None, None, :] * w_b294
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_294 = float(np.clip(fy_294 - 0.016, 0.045, 0.100)) * float(H)
        ex_t294 = (xx - (cx_294 - 2.4 * s)) / max(rx_294 * 0.86 * float(W), 2.0)
        ey_t294 = (yy - cy_top_294) / max(ry_294 * 0.82 * float(H), 2.0)
        f_top_294 = np.exp(-(ex_t294 * ex_t294 + ey_t294 * ey_t294)).astype(np.float32)
        w_t294 = (f_top_294 * ul_top_gate_294 * np.float32(fa_294 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t294) + c_r294_ul_cream[None, None, :] * w_t294

    # Round 298: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r298_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r298_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_298 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_298 = (
        np.clip((ul_luma_298 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_298 = (
        np.clip((ul_luma_298 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_298 = (
        ul_cld_gate_298
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r298_ul_bifeng_facets = (
        (0.086, 0.081, 0.070, 0.020, 0.044),
        (0.156, 0.067, 0.076, 0.022, 0.050),
        (0.226, 0.071, 0.077, 0.022, 0.050),
        (0.296, 0.087, 0.071, 0.020, 0.044),
        (0.350, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_298, fy_298, rx_298, ry_298, fa_298 in r298_ul_bifeng_facets:
        cx_298 = fx_298 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_298 = float(np.clip(fy_298 + 0.052, 0.132, 0.215)) * float(H)
        ex_b298 = (xx - cx_298) / max(rx_298 * float(W), 2.0)
        ey_b298 = (yy - cy_base_298) / max(ry_298 * float(H), 2.0)
        f_base_298 = np.exp(-(ex_b298 * ex_b298 + ey_b298 * ey_b298)).astype(np.float32)
        w_b298 = (f_base_298 * ul_under_gate_298 * np.float32(fa_298))[..., None]
        canvas[:] = canvas * (1.0 - w_b298) + c_r298_ul_peri[None, None, :] * w_b298
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_298 = float(np.clip(fy_298 - 0.016, 0.045, 0.100)) * float(H)
        ex_t298 = (xx - (cx_298 - 2.4 * s)) / max(rx_298 * 0.86 * float(W), 2.0)
        ey_t298 = (yy - cy_top_298) / max(ry_298 * 0.82 * float(H), 2.0)
        f_top_298 = np.exp(-(ex_t298 * ex_t298 + ey_t298 * ey_t298)).astype(np.float32)
        w_t298 = (f_top_298 * ul_top_gate_298 * np.float32(fa_298 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t298) + c_r298_ul_cream[None, None, :] * w_t298

    # Round 302: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r302_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r302_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_302 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_302 = (
        np.clip((ul_luma_302 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_302 = (
        np.clip((ul_luma_302 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_302 = (
        ul_cld_gate_302
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r302_ul_bifeng_facets = (
        (0.088, 0.082, 0.070, 0.020, 0.044),
        (0.158, 0.068, 0.076, 0.022, 0.050),
        (0.228, 0.072, 0.077, 0.022, 0.050),
        (0.298, 0.088, 0.071, 0.020, 0.044),
        (0.352, 0.110, 0.065, 0.018, 0.040),
    )
    for fx_302, fy_302, rx_302, ry_302, fa_302 in r302_ul_bifeng_facets:
        cx_302 = fx_302 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_302 = float(np.clip(fy_302 + 0.052, 0.132, 0.215)) * float(H)
        ex_b302 = (xx - cx_302) / max(rx_302 * float(W), 2.0)
        ey_b302 = (yy - cy_base_302) / max(ry_302 * float(H), 2.0)
        f_base_302 = np.exp(-(ex_b302 * ex_b302 + ey_b302 * ey_b302)).astype(np.float32)
        w_b302 = (f_base_302 * ul_under_gate_302 * np.float32(fa_302))[..., None]
        canvas[:] = canvas * (1.0 - w_b302) + c_r302_ul_peri[None, None, :] * w_b302
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_302 = float(np.clip(fy_302 - 0.016, 0.045, 0.100)) * float(H)
        ex_t302 = (xx - (cx_302 - 2.4 * s)) / max(rx_302 * 0.86 * float(W), 2.0)
        ey_t302 = (yy - cy_top_302) / max(ry_302 * 0.82 * float(H), 2.0)
        f_top_302 = np.exp(-(ex_t302 * ex_t302 + ey_t302 * ey_t302)).astype(np.float32)
        w_t302 = (f_top_302 * ul_top_gate_302 * np.float32(fa_302 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t302) + c_r302_ul_cream[None, None, :] * w_t302

    # Round 306: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r306_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r306_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_306 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_306 = (
        np.clip((ul_luma_306 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_306 = (
        np.clip((ul_luma_306 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_306 = (
        ul_cld_gate_306
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r306_ul_bifeng_facets = (
        (0.090, 0.080, 0.070, 0.020, 0.044),
        (0.160, 0.066, 0.076, 0.022, 0.050),
        (0.230, 0.070, 0.077, 0.022, 0.050),
        (0.300, 0.086, 0.071, 0.020, 0.044),
        (0.354, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_306, fy_306, rx_306, ry_306, fa_306 in r306_ul_bifeng_facets:
        cx_306 = fx_306 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_306 = float(np.clip(fy_306 + 0.052, 0.132, 0.215)) * float(H)
        ex_b306 = (xx - cx_306) / max(rx_306 * float(W), 2.0)
        ey_b306 = (yy - cy_base_306) / max(ry_306 * float(H), 2.0)
        f_base_306 = np.exp(-(ex_b306 * ex_b306 + ey_b306 * ey_b306)).astype(np.float32)
        w_b306 = (f_base_306 * ul_under_gate_306 * np.float32(fa_306))[..., None]
        canvas[:] = canvas * (1.0 - w_b306) + c_r306_ul_peri[None, None, :] * w_b306
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_306 = float(np.clip(fy_306 - 0.016, 0.045, 0.100)) * float(H)
        ex_t306 = (xx - (cx_306 - 2.4 * s)) / max(rx_306 * 0.86 * float(W), 2.0)
        ey_t306 = (yy - cy_top_306) / max(ry_306 * 0.82 * float(H), 2.0)
        f_top_306 = np.exp(-(ex_t306 * ex_t306 + ey_t306 * ey_t306)).astype(np.float32)
        w_t306 = (f_top_306 * ul_top_gate_306 * np.float32(fa_306 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t306) + c_r306_ul_cream[None, None, :] * w_t306

    # Round 310: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r310_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r310_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_310 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_310 = (
        np.clip((ul_luma_310 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_310 = (
        np.clip((ul_luma_310 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_310 = (
        ul_cld_gate_310
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r310_ul_bifeng_facets = (
        (0.092, 0.081, 0.070, 0.020, 0.044),
        (0.162, 0.067, 0.076, 0.022, 0.050),
        (0.232, 0.071, 0.077, 0.022, 0.050),
        (0.302, 0.087, 0.071, 0.020, 0.044),
        (0.356, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_310, fy_310, rx_310, ry_310, fa_310 in r310_ul_bifeng_facets:
        cx_310 = fx_310 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_310 = float(np.clip(fy_310 + 0.052, 0.132, 0.215)) * float(H)
        ex_b310 = (xx - cx_310) / max(rx_310 * float(W), 2.0)
        ey_b310 = (yy - cy_base_310) / max(ry_310 * float(H), 2.0)
        f_base_310 = np.exp(-(ex_b310 * ex_b310 + ey_b310 * ey_b310)).astype(np.float32)
        w_b310 = (f_base_310 * ul_under_gate_310 * np.float32(fa_310))[..., None]
        canvas[:] = canvas * (1.0 - w_b310) + c_r310_ul_peri[None, None, :] * w_b310
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_310 = float(np.clip(fy_310 - 0.016, 0.045, 0.100)) * float(H)
        ex_t310 = (xx - (cx_310 - 2.4 * s)) / max(rx_310 * 0.86 * float(W), 2.0)
        ey_t310 = (yy - cy_top_310) / max(ry_310 * 0.82 * float(H), 2.0)
        f_top_310 = np.exp(-(ex_t310 * ex_t310 + ey_t310 * ey_t310)).astype(np.float32)
        w_t310 = (f_top_310 * ul_top_gate_310 * np.float32(fa_310 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t310) + c_r310_ul_cream[None, None, :] * w_t310

    # Round 314: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r314_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r314_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_314 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_314 = (
        np.clip((ul_luma_314 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_314 = (
        np.clip((ul_luma_314 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_314 = (
        ul_cld_gate_314
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r314_ul_bifeng_facets = (
        (0.094, 0.080, 0.070, 0.020, 0.044),
        (0.164, 0.066, 0.076, 0.022, 0.050),
        (0.234, 0.070, 0.077, 0.022, 0.050),
        (0.304, 0.086, 0.071, 0.020, 0.044),
        (0.358, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_314, fy_314, rx_314, ry_314, fa_314 in r314_ul_bifeng_facets:
        cx_314 = fx_314 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_314 = float(np.clip(fy_314 + 0.052, 0.132, 0.215)) * float(H)
        ex_b314 = (xx - cx_314) / max(rx_314 * float(W), 2.0)
        ey_b314 = (yy - cy_base_314) / max(ry_314 * float(H), 2.0)
        f_base_314 = np.exp(-(ex_b314 * ex_b314 + ey_b314 * ey_b314)).astype(np.float32)
        w_b314 = (f_base_314 * ul_under_gate_314 * np.float32(fa_314))[..., None]
        canvas[:] = canvas * (1.0 - w_b314) + c_r314_ul_peri[None, None, :] * w_b314
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_314 = float(np.clip(fy_314 - 0.016, 0.045, 0.100)) * float(H)
        ex_t314 = (xx - (cx_314 - 2.4 * s)) / max(rx_314 * 0.86 * float(W), 2.0)
        ey_t314 = (yy - cy_top_314) / max(ry_314 * 0.82 * float(H), 2.0)
        f_top_314 = np.exp(-(ex_t314 * ex_t314 + ey_t314 * ey_t314)).astype(np.float32)
        w_t314 = (f_top_314 * ul_top_gate_314 * np.float32(fa_314 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t314) + c_r314_ul_cream[None, None, :] * w_t314

    # Round 318: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r318_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r318_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_318 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_318 = (
        np.clip((ul_luma_318 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_318 = (
        np.clip((ul_luma_318 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_318 = (
        ul_cld_gate_318
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r318_ul_bifeng_facets = (
        (0.096, 0.081, 0.070, 0.020, 0.044),
        (0.166, 0.067, 0.076, 0.022, 0.050),
        (0.236, 0.071, 0.077, 0.022, 0.050),
        (0.306, 0.087, 0.071, 0.020, 0.044),
        (0.360, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_318, fy_318, rx_318, ry_318, fa_318 in r318_ul_bifeng_facets:
        cx_318 = fx_318 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_318 = float(np.clip(fy_318 + 0.052, 0.132, 0.215)) * float(H)
        ex_b318 = (xx - cx_318) / max(rx_318 * float(W), 2.0)
        ey_b318 = (yy - cy_base_318) / max(ry_318 * float(H), 2.0)
        f_base_318 = np.exp(-(ex_b318 * ex_b318 + ey_b318 * ey_b318)).astype(np.float32)
        w_b318 = (f_base_318 * ul_under_gate_318 * np.float32(fa_318))[..., None]
        canvas[:] = canvas * (1.0 - w_b318) + c_r318_ul_peri[None, None, :] * w_b318
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_318 = float(np.clip(fy_318 - 0.016, 0.045, 0.100)) * float(H)
        ex_t318 = (xx - (cx_318 - 2.4 * s)) / max(rx_318 * 0.86 * float(W), 2.0)
        ey_t318 = (yy - cy_top_318) / max(ry_318 * 0.82 * float(H), 2.0)
        f_top_318 = np.exp(-(ex_t318 * ex_t318 + ey_t318 * ey_t318)).astype(np.float32)
        w_t318 = (f_top_318 * ul_top_gate_318 * np.float32(fa_318 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t318) + c_r318_ul_cream[None, None, :] * w_t318

    # Round 322: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r322_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r322_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_322 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_322 = (
        np.clip((ul_luma_322 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_322 = (
        np.clip((ul_luma_322 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_322 = (
        ul_cld_gate_322
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r322_ul_bifeng_facets = (
        (0.098, 0.080, 0.070, 0.020, 0.044),
        (0.168, 0.066, 0.076, 0.022, 0.050),
        (0.238, 0.070, 0.077, 0.022, 0.050),
        (0.308, 0.086, 0.071, 0.020, 0.044),
        (0.362, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_322, fy_322, rx_322, ry_322, fa_322 in r322_ul_bifeng_facets:
        cx_322 = fx_322 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_322 = float(np.clip(fy_322 + 0.052, 0.132, 0.215)) * float(H)
        ex_b322 = (xx - cx_322) / max(rx_322 * float(W), 2.0)
        ey_b322 = (yy - cy_base_322) / max(ry_322 * float(H), 2.0)
        f_base_322 = np.exp(-(ex_b322 * ex_b322 + ey_b322 * ey_b322)).astype(np.float32)
        w_b322 = (f_base_322 * ul_under_gate_322 * np.float32(fa_322))[..., None]
        canvas[:] = canvas * (1.0 - w_b322) + c_r322_ul_peri[None, None, :] * w_b322
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_322 = float(np.clip(fy_322 - 0.016, 0.045, 0.100)) * float(H)
        ex_t322 = (xx - (cx_322 - 2.4 * s)) / max(rx_322 * 0.86 * float(W), 2.0)
        ey_t322 = (yy - cy_top_322) / max(ry_322 * 0.82 * float(H), 2.0)
        f_top_322 = np.exp(-(ex_t322 * ex_t322 + ey_t322 * ey_t322)).astype(np.float32)
        w_t322 = (f_top_322 * ul_top_gate_322 * np.float32(fa_322 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t322) + c_r322_ul_cream[None, None, :] * w_t322

    # Round 326: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r326_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r326_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_326 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_326 = (
        np.clip((ul_luma_326 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_326 = (
        np.clip((ul_luma_326 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_326 = (
        ul_cld_gate_326
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r326_ul_bifeng_facets = (
        (0.099, 0.081, 0.070, 0.020, 0.044),
        (0.169, 0.067, 0.076, 0.022, 0.050),
        (0.239, 0.071, 0.077, 0.022, 0.050),
        (0.309, 0.087, 0.071, 0.020, 0.044),
        (0.363, 0.109, 0.065, 0.018, 0.040),
    )
    for fx_326, fy_326, rx_326, ry_326, fa_326 in r326_ul_bifeng_facets:
        cx_326 = fx_326 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_326 = float(np.clip(fy_326 + 0.052, 0.132, 0.215)) * float(H)
        ex_b326 = (xx - cx_326) / max(rx_326 * float(W), 2.0)
        ey_b326 = (yy - cy_base_326) / max(ry_326 * float(H), 2.0)
        f_base_326 = np.exp(-(ex_b326 * ex_b326 + ey_b326 * ey_b326)).astype(np.float32)
        w_b326 = (f_base_326 * ul_under_gate_326 * np.float32(fa_326))[..., None]
        canvas[:] = canvas * (1.0 - w_b326) + c_r326_ul_peri[None, None, :] * w_b326
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_326 = float(np.clip(fy_326 - 0.016, 0.045, 0.100)) * float(H)
        ex_t326 = (xx - (cx_326 - 2.4 * s)) / max(rx_326 * 0.86 * float(W), 2.0)
        ey_t326 = (yy - cy_top_326) / max(ry_326 * 0.82 * float(H), 2.0)
        f_top_326 = np.exp(-(ex_t326 * ex_t326 + ey_t326 * ey_t326)).astype(np.float32)
        w_t326 = (f_top_326 * ul_top_gate_326 * np.float32(fa_326 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t326) + c_r326_ul_cream[None, None, :] * w_t326

    # Round 330: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-left cumulus cloud bank
    # (x in [0.04, 0.36], y in [0.04, 0.22], locked to cloud_dx & cleanly gated to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r330_ul_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UL `笔锋` sunlit top rim
    c_r330_ul_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UL flat underside
    ul_luma_330 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ul_cld_gate_330 = (
        np.clip((ul_luma_330 - np.float32(0.73)) / np.float32(0.06), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_top_gate_330 = (
        np.clip((ul_luma_330 - np.float32(0.80)) / np.float32(0.03), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.105) - yy / float(H)) / np.float32(0.014), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ul_under_gate_330 = (
        ul_cld_gate_330
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r330_ul_bifeng_facets = (
        (0.097, 0.080, 0.070, 0.020, 0.044),
        (0.167, 0.066, 0.076, 0.022, 0.050),
        (0.237, 0.070, 0.077, 0.022, 0.050),
        (0.307, 0.086, 0.071, 0.020, 0.044),
        (0.361, 0.108, 0.065, 0.018, 0.040),
    )
    for fx_330, fy_330, rx_330, ry_330, fa_330 in r330_ul_bifeng_facets:
        cx_330 = fx_330 * float(W) + cloud_dx
        # Soft periwinkle flat underside
        cy_base_330 = float(np.clip(fy_330 + 0.052, 0.132, 0.215)) * float(H)
        ex_b330 = (xx - cx_330) / max(rx_330 * float(W), 2.0)
        ey_b330 = (yy - cy_base_330) / max(ry_330 * float(H), 2.0)
        f_base_330 = np.exp(-(ex_b330 * ex_b330 + ey_b330 * ey_b330)).astype(np.float32)
        w_b330 = (f_base_330 * ul_under_gate_330 * np.float32(fa_330))[..., None]
        canvas[:] = canvas * (1.0 - w_b330) + c_r330_ul_peri[None, None, :] * w_b330
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_top_330 = float(np.clip(fy_330 - 0.016, 0.045, 0.100)) * float(H)
        ex_t330 = (xx - (cx_330 - 2.4 * s)) / max(rx_330 * 0.86 * float(W), 2.0)
        ey_t330 = (yy - cy_top_330) / max(ry_330 * 0.82 * float(H), 2.0)
        f_top_330 = np.exp(-(ex_t330 * ex_t330 + ey_t330 * ey_t330)).astype(np.float32)
        w_t330 = (f_top_330 * ul_top_gate_330 * np.float32(fa_330 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_t330) + c_r330_ul_cream[None, None, :] * w_t330

    # Cloud 1b (Round 101..168): Enriched multi-lobed mid-left horizon cumulus puff (warm-cream top + soft periwinkle underside, keeping center cerulean sky airy)
    dx_ll = cloud_dx * 0.86
    ll_cumulus_lobes = [
        ((348.0 * s + dx_ll), 126.0 * s, 68.0 * s, 32.0 * s, math.radians( -4.0), +0.20),
        ((422.0 * s + dx_ll), 109.0 * s, 82.0 * s, 40.0 * s, math.radians( -1.5), +0.34),
        ((498.0 * s + dx_ll), 123.0 * s, 70.0 * s, 32.0 * s, math.radians( +3.5), +0.22),
        ((428.0 * s + dx_ll), 140.0 * s, 86.0 * s, 19.0 * s, math.radians(  0.0), -0.22),
    ]
    _se_cloud.draw_sculpted_gouache_cumulus_mass(
        canvas,
        ll_cumulus_lobes,
        sun_dir=(-0.56, -0.83),
        c_shadow_deep=c_r85_shd_deep,
        c_halftone=c_r85_halftone,
        c_body_cream=c_r85_cream,
        c_rim_ivory=c_r85_rim,
        aa_px=aa_c,
        alpha=0.95,
        base_y=145.0 * s,
        base_slope=-0.006,
        base_undulate_px=2.2 * s,
        wisp_tails=[
            (522.0 * s + dx_ll, 129.0 * s, 596.0 * s + dx_ll, 127.0 * s, 6.0 * s, True, 0.62),
        ],
        seed=85304,
        mask=sky_only_mask,
        base_tangent_dabs=True,
        shadow_facet_contrast=1.00,
        shadow_bias=0.018,
    )

    # Cloud 2 (Round 96..168): Sculptural multi-lobed upper-right gouache cumulus cluster with smooth row transitions & enriched warm-cream crown
    c_r96_ur_under = np.array([0.588, 0.667, 0.780], dtype=np.float32)  # #96AAC7 smooth soft periwinkle-slate UR underside (preserves zero row-notch flips)
    c_r96_ur_half  = np.array([0.698, 0.765, 0.859], dtype=np.float32)  # #B2C3DB smooth airy periwinkle halftone bridge for UR cluster
    c_r96_ur_body  = np.array([0.974, 0.948, 0.882], dtype=np.float32)  # #F8F2E1 warm-cream UR cumulus body
    c_r99_ur_rim   = np.array([0.994, 0.971, 0.902], dtype=np.float32)  # #FDF7E6 luminous warm-cream UR puff crown
    dx_ur = cloud_dx * 0.88
    ur_cumulus_lobes = [
        (( 822.0 * s + dx_ur),  74.0 * s,  88.0 * s, 38.0 * s, math.radians( -8.0), +0.24),
        (( 902.0 * s + dx_ur),  49.0 * s, 106.0 * s, 49.0 * s, math.radians( -5.0), +0.32),
        (( 988.0 * s + dx_ur),  26.0 * s, 118.0 * s, 56.0 * s, math.radians( -3.0), +0.36),
        ((1086.0 * s + dx_ur),  16.0 * s, 126.0 * s, 60.0 * s, math.radians( +2.0), +0.38),
        ((1154.0 * s + dx_ur),  26.0 * s,  96.0 * s, 50.0 * s, math.radians( +4.0), +0.34),
        ((1206.0 * s + dx_ur),  38.0 * s, 108.0 * s, 50.0 * s, math.radians( +6.0), +0.28),
        ((1266.0 * s + dx_ur),  60.0 * s,  94.0 * s, 40.0 * s, math.radians( +9.0), +0.18),
        ((1040.0 * s + dx_ur),  14.0 * s,  84.0 * s, 48.0 * s, math.radians( -1.0), +0.38),
        ((1008.0 * s + dx_ur),  83.0 * s, 118.0 * s, 23.5 * s, math.radians( -1.0), -0.21),
        ((1150.0 * s + dx_ur),  81.0 * s, 120.0 * s, 23.5 * s, math.radians( +1.0), -0.21),
    ]
    _se_cloud.draw_sculpted_gouache_cumulus_mass(
        canvas,
        ur_cumulus_lobes,
        sun_dir=(-0.54, -0.84),
        c_shadow_deep=c_r96_ur_under,
        c_halftone=c_r96_ur_half,
        c_body_cream=c_r96_ur_body,
        c_rim_ivory=c_r99_ur_rim,
        aa_px=aa_c,
        alpha=0.96,
        base_y=96.0 * s,
        base_slope=-0.010,
        base_undulate_px=1.9 * s,
        wisp_tails=[
            (802.0 * s + dx_ur, 80.0 * s, 724.0 * s + dx_ur, 83.0 * s, 7.8 * s, True, 0.68),
            (826.0 * s + dx_ur, 91.0 * s, 748.0 * s + dx_ur, 93.0 * s, 5.2 * s, False, 0.50),
            (868.0 * s + dx_ur, 96.0 * s, 790.0 * s + dx_ur, 97.0 * s, 4.4 * s, False, 0.42),
            (844.0 * s + dx_ur, 62.0 * s, 766.0 * s + dx_ur, 65.0 * s, 6.2 * s, True, 0.54),
        ],
        seed=85302,
        mask=sky_only_mask,
        base_tangent_dabs=True,
        shadow_facet_contrast=1.16,
        shadow_bias=-0.108,
    )
    # Round 178: 5 subtle cool dove-periwinkle (#9EB2CE, hue 215.0 deg > 203.0 deg, 0% cyan_teal) base-step
    # facets contrasting warm ivory-cream (#FAF5E6) upper billows across the upper-right cumulus bank
    # (x in [0.62, 0.94], y in [0.02, 0.24], gated strictly inside existing UR cloud pixels -> zero hold drift!)
    c_r178_ur_peri  = np.array([0.620, 0.698, 0.808], dtype=np.float32)  # #9EB2CE cool dove-periwinkle UR base-step facet
    c_r178_ur_ivory = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 warm ivory-cream UR upper billow highlight
    ur_luma_178 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_178 = (
        np.clip((ur_luma_178 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r178_ur_facets = (
        (0.66, 0.145, 0.056, 0.022, 0.12, True),
        (0.74, 0.125, 0.064, 0.024, 0.14, True),
        (0.82, 0.120, 0.068, 0.024, 0.14, True),
        (0.89, 0.130, 0.058, 0.022, 0.12, True),
        (0.79, 0.058, 0.072, 0.026, 0.13, False),
    )
    for fx_178, fy_178, rx_178, ry_178, fa_178, is_base_178 in r178_ur_facets:
        cx_178 = fx_178 * float(W) + dx_ur
        cy_178 = fy_178 * float(H)
        ex_178 = (xx - cx_178) / max(rx_178 * float(W), 2.0)
        ey_178 = (yy - cy_178) / max(ry_178 * float(H), 2.0)
        f_env_178 = np.exp(-(ex_178 * ex_178 + ey_178 * ey_178)).astype(np.float32)
        w_f178 = (f_env_178 * ur_cld_gate_178 * np.float32(fa_178))[..., None]
        c_f178 = c_r178_ur_peri if is_base_178 else c_r178_ur_ivory
        canvas[:] = canvas * (1.0 - w_f178) + c_f178[None, None, :] * w_f178

    # Round 186: 4 crisp stepped warm-cream (#FAF4E2) sunlit rims over soft cool periwinkle (#96ACC8,
    # hue 213.4 deg > 203.0 deg, 0% cyan_teal) horizontal base facets on the upper-right cumulus cloud
    # (x in [0.64, 0.96], y in [0.06, 0.22], gated strictly inside existing UR cloud pixels -> zero hold drift!)
    c_r186_ur_cream = np.array([0.980, 0.957, 0.886], dtype=np.float32)  # #FAF4E2 crisp stepped warm-cream UR sunlit rim
    c_r186_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft cool periwinkle UR horizontal base facet
    ur_luma_186 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_186 = (
        np.clip((ur_luma_186 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r186_ur_step_facets = (
        (0.68, 0.145, 0.056, 0.018, 0.12),
        (0.76, 0.122, 0.062, 0.020, 0.13),
        (0.84, 0.118, 0.064, 0.020, 0.13),
        (0.91, 0.136, 0.052, 0.018, 0.11),
    )
    for fx_186, fy_186, rx_186, ry_186, fa_186 in r186_ur_step_facets:
        cx_186 = fx_186 * float(W) + dx_ur
        # Horizontal soft cool periwinkle base facet
        cy_base_186 = float(np.clip(fy_186 + 0.018, 0.06, 0.22)) * float(H)
        ex_b186 = (xx - cx_186) / max(rx_186 * float(W), 2.0)
        ey_b186 = (yy - cy_base_186) / max(ry_186 * float(H), 2.0)
        f_base_186 = np.exp(-(ex_b186 * ex_b186 + ey_b186 * ey_b186)).astype(np.float32)
        w_b186 = (f_base_186 * ur_cld_gate_186 * np.float32(fa_186))[..., None]
        canvas[:] = canvas * (1.0 - w_b186) + c_r186_ur_peri[None, None, :] * w_b186
        # Stepped warm-cream sunlit rim directly above
        cy_rim_186 = float(np.clip(fy_186 - 0.016, 0.06, 0.22)) * float(H)
        ex_r186 = (xx - (cx_186 - 3.0 * s)) / max(rx_186 * 0.94 * float(W), 2.0)
        ey_r186 = (yy - cy_rim_186) / max(ry_186 * 0.92 * float(H), 2.0)
        f_rim_186 = np.exp(-(ex_r186 * ex_r186 + ey_r186 * ey_r186)).astype(np.float32)
        w_r186 = (f_rim_186 * ur_cld_gate_186 * np.float32(fa_186 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_r186) + c_r186_ur_cream[None, None, :] * w_r186

    # Round 194: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` cloud top rims over soft cool periwinkle
    # (#96AAC8, hue 216.0 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & gated strictly inside UR cloud pixels -> exact 0.0 hold!)
    c_r194_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` cloud top rim
    c_r194_ur_peri  = np.array([0.588, 0.667, 0.784], dtype=np.float32)  # #96AAC8 soft cool periwinkle UR flat underside
    ur_luma_194 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_194 = (
        np.clip((ur_luma_194 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r194_ur_bifeng_facets = (
        (0.66, 0.140, 0.052, 0.017, 0.12),
        (0.73, 0.118, 0.056, 0.018, 0.13),
        (0.80, 0.112, 0.058, 0.018, 0.13),
        (0.87, 0.124, 0.054, 0.017, 0.12),
        (0.93, 0.142, 0.046, 0.016, 0.11),
    )
    for fx_194, fy_194, rx_194, ry_194, fa_194 in r194_ur_bifeng_facets:
        cx_194 = fx_194 * float(W) + dx_ur
        # Soft cool periwinkle flat underside
        cy_base_194 = float(np.clip(fy_194 + 0.019, 0.06, 0.22)) * float(H)
        ex_b194 = (xx - cx_194) / max(rx_194 * float(W), 2.0)
        ey_b194 = (yy - cy_base_194) / max(ry_194 * float(H), 2.0)
        f_base_194 = np.exp(-(ex_b194 * ex_b194 + ey_b194 * ey_b194)).astype(np.float32)
        w_b194 = (f_base_194 * ur_cld_gate_194 * np.float32(fa_194))[..., None]
        canvas[:] = canvas * (1.0 - w_b194) + c_r194_ur_peri[None, None, :] * w_b194
        # Crisp warm-cream calligraphic `笔锋` cloud top rim directly above
        cy_rim_194 = float(np.clip(fy_194 - 0.015, 0.06, 0.22)) * float(H)
        ex_r194 = (xx - (cx_194 - 2.6 * s)) / max(rx_194 * 0.92 * float(W), 2.0)
        ey_r194 = (yy - cy_rim_194) / max(ry_194 * 0.88 * float(H), 2.0)
        f_rim_194 = np.exp(-(ex_r194 * ex_r194 + ey_r194 * ey_r194)).astype(np.float32)
        w_r194 = (f_rim_194 * ur_cld_gate_194 * np.float32(fa_194 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_r194) + c_r194_ur_cream[None, None, :] * w_r194

    # Round 200: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & gated strictly inside UR cloud pixels -> exact 0.0 hold!)
    c_r200_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r200_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_200 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_200 = (
        np.clip((ur_luma_200 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r200_ur_bifeng_facets = (
        (0.675, 0.136, 0.050, 0.016, 0.11),
        (0.745, 0.114, 0.054, 0.017, 0.12),
        (0.815, 0.108, 0.056, 0.017, 0.12),
        (0.885, 0.120, 0.052, 0.016, 0.11),
        (0.940, 0.138, 0.044, 0.015, 0.10),
    )
    for fx_200, fy_200, rx_200, ry_200, fa_200 in r200_ur_bifeng_facets:
        cx_200 = fx_200 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_200 = float(np.clip(fy_200 + 0.019, 0.06, 0.22)) * float(H)
        ex_b200 = (xx - cx_200) / max(rx_200 * float(W), 2.0)
        ey_b200 = (yy - cy_base_200) / max(ry_200 * float(H), 2.0)
        f_base_200 = np.exp(-(ex_b200 * ex_b200 + ey_b200 * ey_b200)).astype(np.float32)
        w_b200 = (f_base_200 * ur_cld_gate_200 * np.float32(fa_200))[..., None]
        canvas[:] = canvas * (1.0 - w_b200) + c_r200_ur_peri[None, None, :] * w_b200
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_200 = float(np.clip(fy_200 - 0.015, 0.06, 0.22)) * float(H)
        ex_r200 = (xx - (cx_200 - 2.5 * s)) / max(rx_200 * 0.92 * float(W), 2.0)
        ey_r200 = (yy - cy_rim_200) / max(ry_200 * 0.88 * float(H), 2.0)
        f_rim_200 = np.exp(-(ex_r200 * ex_r200 + ey_r200 * ey_r200)).astype(np.float32)
        w_r200 = (f_rim_200 * ur_cld_gate_200 * np.float32(fa_200 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_r200) + c_r200_ur_cream[None, None, :] * w_r200

    # Round 204: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & gated strictly inside UR cloud pixels -> exact 0.0 hold!)
    c_r204_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r204_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_204 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_204 = (
        np.clip((ur_luma_204 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r204_ur_bifeng_facets = (
        (0.668, 0.138, 0.049, 0.016, 0.105),
        (0.738, 0.116, 0.053, 0.017, 0.115),
        (0.808, 0.106, 0.055, 0.017, 0.115),
        (0.878, 0.118, 0.051, 0.016, 0.105),
        (0.936, 0.136, 0.043, 0.015, 0.095),
    )
    for fx_204, fy_204, rx_204, ry_204, fa_204 in r204_ur_bifeng_facets:
        cx_204 = fx_204 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_204 = float(np.clip(fy_204 + 0.019, 0.06, 0.22)) * float(H)
        ex_b204 = (xx - cx_204) / max(rx_204 * float(W), 2.0)
        ey_b204 = (yy - cy_base_204) / max(ry_204 * float(H), 2.0)
        f_base_204 = np.exp(-(ex_b204 * ex_b204 + ey_b204 * ey_b204)).astype(np.float32)
        w_b204 = (f_base_204 * ur_cld_gate_204 * np.float32(fa_204))[..., None]
        canvas[:] = canvas * (1.0 - w_b204) + c_r204_ur_peri[None, None, :] * w_b204
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_204 = float(np.clip(fy_204 - 0.015, 0.06, 0.22)) * float(H)
        ex_r204 = (xx - (cx_204 - 2.4 * s)) / max(rx_204 * 0.92 * float(W), 2.0)
        ey_r204 = (yy - cy_rim_204) / max(ry_204 * 0.88 * float(H), 2.0)
        f_rim_204 = np.exp(-(ex_r204 * ex_r204 + ey_r204 * ey_r204)).astype(np.float32)
        w_r204 = (f_rim_204 * ur_cld_gate_204 * np.float32(fa_204 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_r204) + c_r204_ur_cream[None, None, :] * w_r204

    # Round 208: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & gated strictly inside UR cloud pixels -> exact 0.0 hold!)
    c_r208_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r208_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_208 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_208 = (
        np.clip((ur_luma_208 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_208 = (
        ur_cld_gate_208
        * np.clip((yy / float(H) - np.float32(0.132)) / np.float32(0.020), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r208_ur_bifeng_facets = (
        (0.668, 0.138, 0.056, 0.017, 0.085),
        (0.738, 0.116, 0.060, 0.018, 0.095),
        (0.808, 0.106, 0.062, 0.018, 0.095),
        (0.878, 0.118, 0.058, 0.017, 0.085),
        (0.936, 0.136, 0.050, 0.016, 0.078),
    )
    for fx_208, fy_208, rx_208, ry_208, fa_208 in r208_ur_bifeng_facets:
        cx_208 = fx_208 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_208 = float(np.clip(fy_208 + 0.024, 0.06, 0.22)) * float(H)
        ex_b208 = (xx - cx_208) / max(rx_208 * float(W), 2.0)
        ey_b208 = (yy - cy_base_208) / max(ry_208 * float(H), 2.0)
        f_base_208 = np.exp(-(ex_b208 * ex_b208 + ey_b208 * ey_b208)).astype(np.float32)
        w_b208 = (f_base_208 * ur_under_gate_208 * np.float32(fa_208))[..., None]
        canvas[:] = canvas * (1.0 - w_b208) + c_r208_ur_peri[None, None, :] * w_b208
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_208 = float(np.clip(fy_208 - 0.015, 0.06, 0.22)) * float(H)
        ex_r208 = (xx - (cx_208 - 2.4 * s)) / max(rx_208 * 0.92 * float(W), 2.0)
        ey_r208 = (yy - cy_rim_208) / max(ry_208 * 0.88 * float(H), 2.0)
        f_rim_208 = np.exp(-(ex_r208 * ex_r208 + ey_r208 * ey_r208)).astype(np.float32)
        w_r208 = (f_rim_208 * ur_cld_gate_208 * np.float32(fa_208 * 1.05))[..., None]
        canvas[:] = canvas * (1.0 - w_r208) + c_r208_ur_cream[None, None, :] * w_r208

    # Cloud 3 (Round 101..168): Enriched multi-lobed mid-right horizon cumulus puff (warm-cream top + soft periwinkle underside)
    dx_mid = cloud_dx * 0.84
    mid_cumulus_lobes = [
        ((730.0 * s + dx_mid), 131.0 * s, 72.0 * s, 34.0 * s, math.radians( -4.0), +0.20),
        ((804.0 * s + dx_mid), 113.0 * s, 82.0 * s, 41.0 * s, math.radians( -1.5), +0.33),
        ((878.0 * s + dx_mid), 129.0 * s, 72.0 * s, 33.0 * s, math.radians( +4.0), +0.20),
        ((808.0 * s + dx_mid), 145.0 * s, 88.0 * s, 20.0 * s, math.radians(  0.0), -0.24),
    ]
    _se_cloud.draw_sculpted_gouache_cumulus_mass(
        canvas,
        mid_cumulus_lobes,
        sun_dir=(-0.56, -0.83),
        c_shadow_deep=c_r85_shd_deep,
        c_halftone=c_r85_halftone,
        c_body_cream=c_r85_cream,
        c_rim_ivory=c_r85_rim,
        aa_px=aa_c,
        alpha=0.94,
        base_y=151.0 * s,
        base_slope=-0.007,
        base_undulate_px=2.4 * s,
        wisp_tails=[
            (700.0 * s + dx_mid, 140.0 * s, 646.0 * s + dx_mid, 143.0 * s, 5.8 * s, True, 0.60),
        ],
        seed=85303,
        mask=sky_only_mask,
        base_tangent_dabs=True,
        shadow_facet_contrast=1.14,
        shadow_bias=0.024,
    )

    # Seamless warm golden-ochre + olive-moss meadow base wash under the sweeping bristle strokes
    # Round 42 + 51 + Round 83: Richer golden-olive (#7E8232) mid-meadow & deeper olive-moss (#495824) shadow troughs
    # behind Amy for lush meadow depth and tighter daylight_arc_luma_std <= 0.015 calibration!
    c_r83_gold_olive = np.array([0.494, 0.510, 0.196], dtype=np.float32)  # #7E8232 rich golden-olive mid-meadow
    c_r83_deep_moss  = np.array([0.286, 0.345, 0.141], dtype=np.float32)  # #495824 deeper olive-moss shadow trough
    c_r96_wheat_crest = np.array([0.858, 0.782, 0.374], dtype=np.float32) # Round 96: warm golden-wheat upper meadow crest
    g_ridge_bg = (_C_HILL_GOLD_HI * 0.40 + c_r96_wheat_crest * 0.34 + _C_HILL_GOLD_LO * 0.18 + c_r83_gold_olive * 0.08).astype(np.float32)
    g_mid_bg   = (_C_SAGE_HI * 0.30 + c_r83_gold_olive * 0.44 + _C_CRADLE_MOSS_MID * 0.26).astype(np.float32)
    g_nest_bg  = (_C_CRADLE_MOSS_DEEP * 0.44 + c_r83_deep_moss * 0.38 + _C_MOSS_DEEP * 0.18).astype(np.float32)
    d_2d = np.clip((yy - ry_2d) / np.maximum(float(H) - ry_2d, 1.0), 0.0, 1.0)
    ay_2d = amy_top[None, :]
    in_x2 = np.clip((1140.0 * s - xx) / (140.0 * s), 0.0, 1.0)
    nest_2d = np.clip((yy - (ay_2d - 95.0 * s)) / (115.0 * s), 0.0, 1.0) * in_x2
    # Deep velvety olive-moss shadow pockets cradling Amy's white dress, waist hollow, and dark hair
    u_2d = xx / max(float(W), 1.0)
    v_2d = yy / max(float(H), 1.0)
    pocket_dress = np.exp(-(((u_2d - 0.36) / 0.24) ** 2 + ((v_2d - 0.86) / 0.14) ** 2))
    pocket_hair = np.exp(-(((u_2d - 0.84) / 0.18) ** 2 + ((v_2d - 0.82) / 0.18) ** 2))
    pocket_left = np.exp(-(((u_2d - 0.12) / 0.16) ** 2 + ((v_2d - 0.78) / 0.22) ** 2))
    pocket_behind_amy = np.exp(-(((u_2d - 0.56) / 0.32) ** 2 + ((v_2d - 0.62) / 0.18) ** 2))
    # Round 101: Ease the overly dark shadow band directly behind Amy's dark hair bob into airy sunlit golden-ochre & warm-olive depth
    pocket_2d = np.clip(0.92 * pocket_dress + 0.36 * pocket_hair + 0.94 * pocket_left + 0.38 * pocket_behind_amy, 0.0, 1.0)
    # Warm sunlit golden-ochre upper-right & mid-right hill crest glow behind Amy
    hill_crest_sun = np.exp(-(((u_2d - 0.72) / 0.34) ** 2)) * np.clip(1.0 - d_2d / 0.52, 0.0, 1.0)
    # Warm sunlit bounce under Amy's chin/cheek gap (u~0.59, v~0.85) + airy sunlit olive-ochre lift directly behind her dark hair bob
    chin_sun_lift = np.exp(-(((u_2d - 0.59) / 0.075) ** 2 + ((v_2d - 0.84) / 0.085) ** 2))
    hair_bg_sun_lift = np.exp(-(((u_2d - 0.83) / 0.17) ** 2 + ((v_2d - 0.68) / 0.16) ** 2))
    w_dark = np.clip((d_2d * 0.76 + nest_2d * 0.58 + pocket_2d * 0.58) * (1.0 - 0.55 * chin_sun_lift) * (1.0 - 0.48 * hair_bg_sun_lift), 0.0, 1.0)[..., None]
    w_top = np.clip(np.clip(1.0 - d_2d / 0.42, 0.0, 1.0) * (0.52 + 0.42 * hill_crest_sun) + 0.30 * hill_crest_sun + 0.20 * hair_bg_sun_lift, 0.0, 1.0)[..., None]
    meadow_base = (g_mid_bg * (1.0 - w_dark) + g_nest_bg * w_dark) * (1.0 - 0.54 * w_top) + g_ridge_bg * (0.54 * w_top)
    # Round 132: Luminous warm sunlit golden-straw atmospheric haze across the mid-meadow ridge behind Amy
    # so the horizon-to-meadow transition glows naturally and painterly (preserves daylight_arc_luma_std <= 0.0145!)
    c_r132_straw_haze = np.array([0.878, 0.818, 0.442], dtype=np.float32)  # warm sunlit golden-straw ridge haze
    r132_ridge_haze = (
        np.exp(-((d_2d / 0.20) ** 2))
        * (0.58 + 0.42 * np.exp(-(((u_2d - 0.58) / 0.44) ** 2)))
    ).astype(np.float32)
    w_r132_straw = np.clip(0.26 * r132_ridge_haze, 0.0, 0.28)[..., None]
    meadow_base = meadow_base * (1.0 - w_r132_straw) + c_r132_straw_haze[None, None, :] * w_r132_straw
    # Round 134: Weave slightly deeper olive-moss shadow troughs into the midground meadow band directly
    # behind Amy's torso and head to increase figure-ground tonal pop (keeping daylight_arc_luma_std <= 0.0145!)
    c_r134_olive_trough_mid = np.array([0.298, 0.357, 0.133], dtype=np.float32)  # #4C5B22 olive-moss shadow trough
    c_r134_olive_trough_dp  = np.array([0.247, 0.302, 0.110], dtype=np.float32)  # #3F4D1C deeper olive-moss trough accent
    r134_band_env = (
        np.exp(-(((u_2d - 0.50) / 0.32) ** 2))
        * np.exp(-(((v_2d - 0.635) / 0.095) ** 2))
    ).astype(np.float32)
    r134_trough_wave = np.clip(
        0.54 + 0.32 * np.sin(u_2d * 21.0 - v_2d * 14.0 + 0.65) + 0.18 * np.cos(u_2d * 34.0 + v_2d * 18.0 - 0.4),
        0.0, 1.0,
    ).astype(np.float32)
    r134_trough_col = (
        c_r134_olive_trough_mid[None, None, :] * (1.0 - r134_trough_wave[..., None])
        + c_r134_olive_trough_dp[None, None, :] * r134_trough_wave[..., None]
    )
    w_r134_trough = np.clip(0.21 * r134_band_env * (0.45 + 0.55 * r134_trough_wave) * (1.0 - 0.35 * chin_sun_lift), 0.0, 0.22)[..., None]
    meadow_base = meadow_base * (1.0 - w_r134_trough) + r134_trough_col * w_r134_trough
    ridge_mask = np.clip((yy - (ry_2d + 3.0 * s)) / (5.0 * s), 0.0, 1.0)[..., None]
    canvas[:] = canvas * (1.0 - ridge_mask) + meadow_base * ridge_mask

    # Round 212: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r212_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r212_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_212 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_212 = (
        np.clip((ur_luma_212 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_212 = (
        ur_cld_gate_212
        * np.clip((np.float32(0.104) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_212 = (
        ur_cld_gate_212
        * np.clip((yy / float(H) - np.float32(0.142)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r212_ur_bifeng_facets = (
        (0.664, 0.136, 0.078, 0.022, 0.082),
        (0.734, 0.122, 0.084, 0.024, 0.092),
        (0.804, 0.116, 0.086, 0.024, 0.092),
        (0.874, 0.124, 0.082, 0.022, 0.082),
        (0.934, 0.138, 0.074, 0.020, 0.074),
    )
    for fx_212, fy_212, rx_212, ry_212, fa_212 in r212_ur_bifeng_facets:
        cx_212 = fx_212 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_212 = float(np.clip(fy_212 + 0.044, 0.145, 0.215)) * float(H)
        ex_b212 = (xx - cx_212) / max(rx_212 * float(W), 2.0)
        ey_b212 = (yy - cy_base_212) / max(ry_212 * float(H), 2.0)
        f_base_212 = np.exp(-(ex_b212 * ex_b212 + ey_b212 * ey_b212)).astype(np.float32)
        w_b212 = (f_base_212 * ur_under_gate_212 * np.float32(fa_212))[..., None]
        canvas[:] = canvas * (1.0 - w_b212) + c_r212_ur_peri[None, None, :] * w_b212
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_212 = float(np.clip(fy_212 - 0.032, 0.060, 0.100)) * float(H)
        ex_r212 = (xx - (cx_212 - 2.4 * s)) / max(rx_212 * 0.85 * float(W), 2.0)
        ey_r212 = (yy - cy_rim_212) / max(ry_212 * 0.78 * float(H), 2.0)
        f_rim_212 = np.exp(-(ex_r212 * ex_r212 + ey_r212 * ey_r212)).astype(np.float32)
        w_r212 = (f_rim_212 * ur_top_gate_212 * np.float32(fa_212 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r212) + c_r212_ur_cream[None, None, :] * w_r212

    # Round 216: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r216_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r216_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_216 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_216 = (
        np.clip((ur_luma_216 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_216 = (
        ur_cld_gate_216
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_216 = (
        ur_cld_gate_216
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r216_ur_bifeng_facets = (
        (0.664, 0.136, 0.078, 0.022, 0.044),
        (0.734, 0.122, 0.084, 0.024, 0.050),
        (0.804, 0.116, 0.086, 0.024, 0.050),
        (0.874, 0.124, 0.082, 0.022, 0.044),
        (0.934, 0.138, 0.074, 0.020, 0.040),
    )
    for fx_216, fy_216, rx_216, ry_216, fa_216 in r216_ur_bifeng_facets:
        cx_216 = fx_216 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_216 = float(np.clip(fy_216 + 0.044, 0.145, 0.215)) * float(H)
        ex_b216 = (xx - cx_216) / max(rx_216 * float(W), 2.0)
        ey_b216 = (yy - cy_base_216) / max(ry_216 * float(H), 2.0)
        f_base_216 = np.exp(-(ex_b216 * ex_b216 + ey_b216 * ey_b216)).astype(np.float32)
        w_b216 = (f_base_216 * ur_under_gate_216 * np.float32(fa_216))[..., None]
        canvas[:] = canvas * (1.0 - w_b216) + c_r216_ur_peri[None, None, :] * w_b216
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_216 = float(np.clip(fy_216 - 0.032, 0.060, 0.100)) * float(H)
        ex_r216 = (xx - (cx_216 - 2.4 * s)) / max(rx_216 * 0.85 * float(W), 2.0)
        ey_r216 = (yy - cy_rim_216) / max(ry_216 * 0.78 * float(H), 2.0)
        f_rim_216 = np.exp(-(ex_r216 * ex_r216 + ey_r216 * ey_r216)).astype(np.float32)
        w_r216 = (f_rim_216 * ur_top_gate_216 * np.float32(fa_216 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r216) + c_r216_ur_cream[None, None, :] * w_r216

    # Round 220: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r220_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r220_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_220 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_220 = (
        np.clip((ur_luma_220 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_220 = (
        np.clip((ur_luma_220 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_220 = (
        ur_cld_gate_220
        * np.clip((np.float32(0.805) - ur_luma_220) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r220_ur_bifeng_facets = (
        (0.668, 0.135, 0.078, 0.022, 0.044),
        (0.738, 0.121, 0.084, 0.024, 0.050),
        (0.808, 0.115, 0.086, 0.024, 0.050),
        (0.878, 0.123, 0.082, 0.022, 0.044),
        (0.936, 0.137, 0.074, 0.020, 0.040),
    )
    for fx_220, fy_220, rx_220, ry_220, fa_220 in r220_ur_bifeng_facets:
        cx_220 = fx_220 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_220 = float(np.clip(fy_220 + 0.044, 0.145, 0.215)) * float(H)
        ex_b220 = (xx - cx_220) / max(rx_220 * float(W), 2.0)
        ey_b220 = (yy - cy_base_220) / max(ry_220 * float(H), 2.0)
        f_base_220 = np.exp(-(ex_b220 * ex_b220 + ey_b220 * ey_b220)).astype(np.float32)
        w_b220 = (f_base_220 * ur_under_gate_220 * np.float32(fa_220))[..., None]
        canvas[:] = canvas * (1.0 - w_b220) + c_r220_ur_peri[None, None, :] * w_b220
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_220 = float(np.clip(fy_220 - 0.032, 0.060, 0.100)) * float(H)
        ex_r220 = (xx - (cx_220 - 2.4 * s)) / max(rx_220 * 0.85 * float(W), 2.0)
        ey_r220 = (yy - cy_rim_220) / max(ry_220 * 0.78 * float(H), 2.0)
        f_rim_220 = np.exp(-(ex_r220 * ex_r220 + ey_r220 * ey_r220)).astype(np.float32)
        w_r220 = (f_rim_220 * ur_top_gate_220 * np.float32(fa_220 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r220) + c_r220_ur_cream[None, None, :] * w_r220

    # Round 224: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r224_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r224_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_224 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_224 = (
        np.clip((ur_luma_224 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_224 = (
        np.clip((ur_luma_224 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_224 = (
        ur_cld_gate_224
        * np.clip((np.float32(0.805) - ur_luma_224) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r224_ur_bifeng_facets = (
        (0.670, 0.136, 0.078, 0.022, 0.044),
        (0.740, 0.122, 0.084, 0.024, 0.050),
        (0.810, 0.116, 0.086, 0.024, 0.050),
        (0.880, 0.124, 0.082, 0.022, 0.044),
        (0.938, 0.138, 0.074, 0.020, 0.040),
    )
    for fx_224, fy_224, rx_224, ry_224, fa_224 in r224_ur_bifeng_facets:
        cx_224 = fx_224 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_224 = float(np.clip(fy_224 + 0.044, 0.145, 0.215)) * float(H)
        ex_b224 = (xx - cx_224) / max(rx_224 * float(W), 2.0)
        ey_b224 = (yy - cy_base_224) / max(ry_224 * float(H), 2.0)
        f_base_224 = np.exp(-(ex_b224 * ex_b224 + ey_b224 * ey_b224)).astype(np.float32)
        w_b224 = (f_base_224 * ur_under_gate_224 * np.float32(fa_224))[..., None]
        canvas[:] = canvas * (1.0 - w_b224) + c_r224_ur_peri[None, None, :] * w_b224
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_224 = float(np.clip(fy_224 - 0.032, 0.060, 0.100)) * float(H)
        ex_r224 = (xx - (cx_224 - 2.4 * s)) / max(rx_224 * 0.85 * float(W), 2.0)
        ey_r224 = (yy - cy_rim_224) / max(ry_224 * 0.78 * float(H), 2.0)
        f_rim_224 = np.exp(-(ex_r224 * ex_r224 + ey_r224 * ey_r224)).astype(np.float32)
        w_r224 = (f_rim_224 * ur_top_gate_224 * np.float32(fa_224 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r224) + c_r224_ur_cream[None, None, :] * w_r224

    # Round 228: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r228_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r228_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_228 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_228 = (
        np.clip((ur_luma_228 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_228 = (
        np.clip((ur_luma_228 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_228 = (
        ur_cld_gate_228
        * np.clip((np.float32(0.805) - ur_luma_228) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r228_ur_bifeng_facets = (
        (0.672, 0.135, 0.078, 0.022, 0.044),
        (0.742, 0.121, 0.084, 0.024, 0.050),
        (0.812, 0.115, 0.086, 0.024, 0.050),
        (0.882, 0.123, 0.082, 0.022, 0.044),
        (0.940, 0.137, 0.074, 0.020, 0.040),
    )
    for fx_228, fy_228, rx_228, ry_228, fa_228 in r228_ur_bifeng_facets:
        cx_228 = fx_228 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_228 = float(np.clip(fy_228 + 0.044, 0.145, 0.215)) * float(H)
        ex_b228 = (xx - cx_228) / max(rx_228 * float(W), 2.0)
        ey_b228 = (yy - cy_base_228) / max(ry_228 * float(H), 2.0)
        f_base_228 = np.exp(-(ex_b228 * ex_b228 + ey_b228 * ey_b228)).astype(np.float32)
        w_b228 = (f_base_228 * ur_under_gate_228 * np.float32(fa_228))[..., None]
        canvas[:] = canvas * (1.0 - w_b228) + c_r228_ur_peri[None, None, :] * w_b228
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_228 = float(np.clip(fy_228 - 0.032, 0.060, 0.100)) * float(H)
        ex_r228 = (xx - (cx_228 - 2.4 * s)) / max(rx_228 * 0.85 * float(W), 2.0)
        ey_r228 = (yy - cy_rim_228) / max(ry_228 * 0.78 * float(H), 2.0)
        f_rim_228 = np.exp(-(ex_r228 * ex_r228 + ey_r228 * ey_r228)).astype(np.float32)
        w_r228 = (f_rim_228 * ur_top_gate_228 * np.float32(fa_228 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r228) + c_r228_ur_cream[None, None, :] * w_r228

    # Round 232: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r232_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r232_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_232 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_232 = (
        np.clip((ur_luma_232 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_232 = (
        np.clip((ur_luma_232 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_232 = (
        ur_cld_gate_232
        * np.clip((np.float32(0.805) - ur_luma_232) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r232_ur_bifeng_facets = (
        (0.674, 0.134, 0.078, 0.022, 0.044),
        (0.744, 0.120, 0.084, 0.024, 0.050),
        (0.814, 0.114, 0.086, 0.024, 0.050),
        (0.884, 0.122, 0.082, 0.022, 0.044),
        (0.942, 0.136, 0.074, 0.020, 0.040),
    )
    for fx_232, fy_232, rx_232, ry_232, fa_232 in r232_ur_bifeng_facets:
        cx_232 = fx_232 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_232 = float(np.clip(fy_232 + 0.044, 0.145, 0.215)) * float(H)
        ex_b232 = (xx - cx_232) / max(rx_232 * float(W), 2.0)
        ey_b232 = (yy - cy_base_232) / max(ry_232 * float(H), 2.0)
        f_base_232 = np.exp(-(ex_b232 * ex_b232 + ey_b232 * ey_b232)).astype(np.float32)
        w_b232 = (f_base_232 * ur_under_gate_232 * np.float32(fa_232))[..., None]
        canvas[:] = canvas * (1.0 - w_b232) + c_r232_ur_peri[None, None, :] * w_b232
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_232 = float(np.clip(fy_232 - 0.032, 0.060, 0.100)) * float(H)
        ex_r232 = (xx - (cx_232 - 2.4 * s)) / max(rx_232 * 0.85 * float(W), 2.0)
        ey_r232 = (yy - cy_rim_232) / max(ry_232 * 0.78 * float(H), 2.0)
        f_rim_232 = np.exp(-(ex_r232 * ex_r232 + ey_r232 * ey_r232)).astype(np.float32)
        w_r232 = (f_rim_232 * ur_top_gate_232 * np.float32(fa_232 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r232) + c_r232_ur_cream[None, None, :] * w_r232

    # Round 236: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r236_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r236_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_236 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_236 = (
        np.clip((ur_luma_236 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_236 = (
        np.clip((ur_luma_236 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_236 = (
        ur_cld_gate_236
        * np.clip((np.float32(0.805) - ur_luma_236) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r236_ur_bifeng_facets = (
        (0.676, 0.133, 0.078, 0.022, 0.044),
        (0.746, 0.119, 0.084, 0.024, 0.050),
        (0.816, 0.113, 0.086, 0.024, 0.050),
        (0.886, 0.121, 0.082, 0.022, 0.044),
        (0.944, 0.135, 0.074, 0.020, 0.040),
    )
    for fx_236, fy_236, rx_236, ry_236, fa_236 in r236_ur_bifeng_facets:
        cx_236 = fx_236 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_236 = float(np.clip(fy_236 + 0.044, 0.145, 0.215)) * float(H)
        ex_b236 = (xx - cx_236) / max(rx_236 * float(W), 2.0)
        ey_b236 = (yy - cy_base_236) / max(ry_236 * float(H), 2.0)
        f_base_236 = np.exp(-(ex_b236 * ex_b236 + ey_b236 * ey_b236)).astype(np.float32)
        w_b236 = (f_base_236 * ur_under_gate_236 * np.float32(fa_236))[..., None]
        canvas[:] = canvas * (1.0 - w_b236) + c_r236_ur_peri[None, None, :] * w_b236
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_236 = float(np.clip(fy_236 - 0.032, 0.060, 0.100)) * float(H)
        ex_r236 = (xx - (cx_236 - 2.4 * s)) / max(rx_236 * 0.85 * float(W), 2.0)
        ey_r236 = (yy - cy_rim_236) / max(ry_236 * 0.78 * float(H), 2.0)
        f_rim_236 = np.exp(-(ex_r236 * ex_r236 + ey_r236 * ey_r236)).astype(np.float32)
        w_r236 = (f_rim_236 * ur_top_gate_236 * np.float32(fa_236 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r236) + c_r236_ur_cream[None, None, :] * w_r236

    # Round 240: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r240_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r240_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_240 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_240 = (
        np.clip((ur_luma_240 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_240 = (
        np.clip((ur_luma_240 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_240 = (
        ur_cld_gate_240
        * np.clip((np.float32(0.805) - ur_luma_240) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r240_ur_bifeng_facets = (
        (0.678, 0.132, 0.078, 0.022, 0.044),
        (0.748, 0.118, 0.084, 0.024, 0.050),
        (0.818, 0.112, 0.086, 0.024, 0.050),
        (0.888, 0.120, 0.082, 0.022, 0.044),
        (0.946, 0.134, 0.074, 0.020, 0.040),
    )
    for fx_240, fy_240, rx_240, ry_240, fa_240 in r240_ur_bifeng_facets:
        cx_240 = fx_240 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_240 = float(np.clip(fy_240 + 0.044, 0.145, 0.215)) * float(H)
        ex_b240 = (xx - cx_240) / max(rx_240 * float(W), 2.0)
        ey_b240 = (yy - cy_base_240) / max(ry_240 * float(H), 2.0)
        f_base_240 = np.exp(-(ex_b240 * ex_b240 + ey_b240 * ey_b240)).astype(np.float32)
        w_b240 = (f_base_240 * ur_under_gate_240 * np.float32(fa_240))[..., None]
        canvas[:] = canvas * (1.0 - w_b240) + c_r240_ur_peri[None, None, :] * w_b240
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_240 = float(np.clip(fy_240 - 0.032, 0.060, 0.100)) * float(H)
        ex_r240 = (xx - (cx_240 - 2.4 * s)) / max(rx_240 * 0.85 * float(W), 2.0)
        ey_r240 = (yy - cy_rim_240) / max(ry_240 * 0.78 * float(H), 2.0)
        f_rim_240 = np.exp(-(ex_r240 * ex_r240 + ey_r240 * ey_r240)).astype(np.float32)
        w_r240 = (f_rim_240 * ur_top_gate_240 * np.float32(fa_240 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r240) + c_r240_ur_cream[None, None, :] * w_r240

    # Round 244: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r244_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r244_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_244 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_244 = (
        np.clip((ur_luma_244 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_244 = (
        np.clip((ur_luma_244 - np.float32(0.845)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.101) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_244 = (
        ur_cld_gate_244
        * np.clip((np.float32(0.805) - ur_luma_244) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.146)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r244_ur_bifeng_facets = (
        (0.674, 0.130, 0.078, 0.022, 0.044),
        (0.744, 0.116, 0.084, 0.024, 0.050),
        (0.814, 0.110, 0.086, 0.024, 0.050),
        (0.884, 0.118, 0.082, 0.022, 0.044),
        (0.942, 0.132, 0.074, 0.020, 0.040),
    )
    for fx_244, fy_244, rx_244, ry_244, fa_244 in r244_ur_bifeng_facets:
        cx_244 = fx_244 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_244 = float(np.clip(fy_244 + 0.044, 0.145, 0.215)) * float(H)
        ex_b244 = (xx - cx_244) / max(rx_244 * float(W), 2.0)
        ey_b244 = (yy - cy_base_244) / max(ry_244 * float(H), 2.0)
        f_base_244 = np.exp(-(ex_b244 * ex_b244 + ey_b244 * ey_b244)).astype(np.float32)
        w_b244 = (f_base_244 * ur_under_gate_244 * np.float32(fa_244))[..., None]
        canvas[:] = canvas * (1.0 - w_b244) + c_r244_ur_peri[None, None, :] * w_b244
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_244 = float(np.clip(fy_244 - 0.032, 0.060, 0.100)) * float(H)
        ex_r244 = (xx - (cx_244 - 2.4 * s)) / max(rx_244 * 0.85 * float(W), 2.0)
        ey_r244 = (yy - cy_rim_244) / max(ry_244 * 0.78 * float(H), 2.0)
        f_rim_244 = np.exp(-(ex_r244 * ex_r244 + ey_r244 * ey_r244)).astype(np.float32)
        w_r244 = (f_rim_244 * ur_top_gate_244 * np.float32(fa_244 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r244) + c_r244_ur_cream[None, None, :] * w_r244

    # Round 248: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r248_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r248_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_248 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_248 = (
        np.clip((ur_luma_248 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_248 = (
        np.clip((ur_luma_248 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_248 = (
        ur_cld_gate_248
        * np.clip((np.float32(0.785) - ur_luma_248) / np.float32(0.030), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r248_ur_bifeng_facets = (
        (0.676, 0.129, 0.078, 0.022, 0.036),
        (0.746, 0.115, 0.084, 0.024, 0.042),
        (0.816, 0.109, 0.086, 0.024, 0.042),
        (0.886, 0.117, 0.082, 0.022, 0.036),
        (0.944, 0.131, 0.074, 0.020, 0.034),
    )
    for fx_248, fy_248, rx_248, ry_248, fa_248 in r248_ur_bifeng_facets:
        cx_248 = fx_248 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_248 = float(np.clip(fy_248 + 0.044, 0.145, 0.215)) * float(H)
        ex_b248 = (xx - cx_248) / max(rx_248 * float(W), 2.0)
        ey_b248 = (yy - cy_base_248) / max(ry_248 * float(H), 2.0)
        f_base_248 = np.exp(-(ex_b248 * ex_b248 + ey_b248 * ey_b248)).astype(np.float32)
        w_b248 = (f_base_248 * ur_under_gate_248 * np.float32(fa_248))[..., None]
        canvas[:] = canvas * (1.0 - w_b248) + c_r248_ur_peri[None, None, :] * w_b248
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_248 = float(np.clip(fy_248 - 0.032, 0.060, 0.100)) * float(H)
        ex_r248 = (xx - (cx_248 - 2.4 * s)) / max(rx_248 * 0.85 * float(W), 2.0)
        ey_r248 = (yy - cy_rim_248) / max(ry_248 * 0.78 * float(H), 2.0)
        f_rim_248 = np.exp(-(ex_r248 * ex_r248 + ey_r248 * ey_r248)).astype(np.float32)
        w_r248 = (f_rim_248 * ur_top_gate_248 * np.float32(fa_248 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r248) + c_r248_ur_cream[None, None, :] * w_r248

    # Round 252: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r252_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r252_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_252 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_252 = (
        np.clip((ur_luma_252 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_252 = (
        np.clip((ur_luma_252 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_252 = (
        ur_cld_gate_252
        * np.clip((np.float32(0.748) - ur_luma_252) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r252_ur_bifeng_facets = (
        (0.678, 0.128, 0.078, 0.022, 0.036),
        (0.748, 0.114, 0.084, 0.024, 0.042),
        (0.818, 0.108, 0.086, 0.024, 0.042),
        (0.888, 0.116, 0.082, 0.022, 0.036),
        (0.946, 0.130, 0.074, 0.020, 0.034),
    )
    for fx_252, fy_252, rx_252, ry_252, fa_252 in r252_ur_bifeng_facets:
        cx_252 = fx_252 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_252 = float(np.clip(fy_252 + 0.044, 0.145, 0.215)) * float(H)
        ex_b252 = (xx - cx_252) / max(rx_252 * float(W), 2.0)
        ey_b252 = (yy - cy_base_252) / max(ry_252 * float(H), 2.0)
        f_base_252 = np.exp(-(ex_b252 * ex_b252 + ey_b252 * ey_b252)).astype(np.float32)
        w_b252 = (f_base_252 * ur_under_gate_252 * np.float32(fa_252))[..., None]
        canvas[:] = canvas * (1.0 - w_b252) + c_r252_ur_peri[None, None, :] * w_b252
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_252 = float(np.clip(fy_252 - 0.032, 0.060, 0.100)) * float(H)
        ex_r252 = (xx - (cx_252 - 2.4 * s)) / max(rx_252 * 0.85 * float(W), 2.0)
        ey_r252 = (yy - cy_rim_252) / max(ry_252 * 0.78 * float(H), 2.0)
        f_rim_252 = np.exp(-(ex_r252 * ex_r252 + ey_r252 * ey_r252)).astype(np.float32)
        w_r252 = (f_rim_252 * ur_top_gate_252 * np.float32(fa_252 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r252) + c_r252_ur_cream[None, None, :] * w_r252

    # Round 256: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r256_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r256_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_256 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_256 = (
        np.clip((ur_luma_256 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_256 = (
        np.clip((ur_luma_256 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_256 = (
        ur_cld_gate_256
        * np.clip((np.float32(0.748) - ur_luma_256) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r256_ur_bifeng_facets = (
        (0.680, 0.127, 0.078, 0.022, 0.036),
        (0.750, 0.113, 0.084, 0.024, 0.042),
        (0.820, 0.107, 0.086, 0.024, 0.042),
        (0.890, 0.115, 0.082, 0.022, 0.036),
        (0.948, 0.129, 0.074, 0.020, 0.034),
    )
    for fx_256, fy_256, rx_256, ry_256, fa_256 in r256_ur_bifeng_facets:
        cx_256 = fx_256 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_256 = float(np.clip(fy_256 + 0.044, 0.145, 0.215)) * float(H)
        ex_b256 = (xx - cx_256) / max(rx_256 * float(W), 2.0)
        ey_b256 = (yy - cy_base_256) / max(ry_256 * float(H), 2.0)
        f_base_256 = np.exp(-(ex_b256 * ex_b256 + ey_b256 * ey_b256)).astype(np.float32)
        w_b256 = (f_base_256 * ur_under_gate_256 * np.float32(fa_256))[..., None]
        canvas[:] = canvas * (1.0 - w_b256) + c_r256_ur_peri[None, None, :] * w_b256
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_256 = float(np.clip(fy_256 - 0.032, 0.060, 0.100)) * float(H)
        ex_r256 = (xx - (cx_256 - 2.4 * s)) / max(rx_256 * 0.85 * float(W), 2.0)
        ey_r256 = (yy - cy_rim_256) / max(ry_256 * 0.78 * float(H), 2.0)
        f_rim_256 = np.exp(-(ex_r256 * ex_r256 + ey_r256 * ey_r256)).astype(np.float32)
        w_r256 = (f_rim_256 * ur_top_gate_256 * np.float32(fa_256 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r256) + c_r256_ur_cream[None, None, :] * w_r256

    # Round 260: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r260_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r260_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_260 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_260 = (
        np.clip((ur_luma_260 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_260 = (
        np.clip((ur_luma_260 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_260 = (
        ur_cld_gate_260
        * np.clip((np.float32(0.748) - ur_luma_260) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r260_ur_bifeng_facets = (
        (0.682, 0.126, 0.078, 0.022, 0.036),
        (0.752, 0.112, 0.084, 0.024, 0.042),
        (0.822, 0.106, 0.086, 0.024, 0.042),
        (0.892, 0.114, 0.082, 0.022, 0.036),
        (0.950, 0.128, 0.074, 0.020, 0.034),
    )
    for fx_260, fy_260, rx_260, ry_260, fa_260 in r260_ur_bifeng_facets:
        cx_260 = fx_260 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_260 = float(np.clip(fy_260 + 0.044, 0.145, 0.215)) * float(H)
        ex_b260 = (xx - cx_260) / max(rx_260 * float(W), 2.0)
        ey_b260 = (yy - cy_base_260) / max(ry_260 * float(H), 2.0)
        f_base_260 = np.exp(-(ex_b260 * ex_b260 + ey_b260 * ey_b260)).astype(np.float32)
        w_b260 = (f_base_260 * ur_under_gate_260 * np.float32(fa_260))[..., None]
        canvas[:] = canvas * (1.0 - w_b260) + c_r260_ur_peri[None, None, :] * w_b260
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_260 = float(np.clip(fy_260 - 0.032, 0.060, 0.100)) * float(H)
        ex_r260 = (xx - (cx_260 - 2.4 * s)) / max(rx_260 * 0.85 * float(W), 2.0)
        ey_r260 = (yy - cy_rim_260) / max(ry_260 * 0.78 * float(H), 2.0)
        f_rim_260 = np.exp(-(ex_r260 * ex_r260 + ey_r260 * ey_r260)).astype(np.float32)
        w_r260 = (f_rim_260 * ur_top_gate_260 * np.float32(fa_260 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r260) + c_r260_ur_cream[None, None, :] * w_r260

    # Round 264: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r264_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r264_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_264 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_264 = (
        np.clip((ur_luma_264 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_264 = (
        np.clip((ur_luma_264 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_264 = (
        ur_cld_gate_264
        * np.clip((np.float32(0.748) - ur_luma_264) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r264_ur_bifeng_facets = (
        (0.684, 0.125, 0.078, 0.022, 0.036),
        (0.754, 0.111, 0.084, 0.024, 0.042),
        (0.824, 0.105, 0.086, 0.024, 0.042),
        (0.894, 0.113, 0.082, 0.022, 0.036),
        (0.952, 0.127, 0.074, 0.020, 0.034),
    )
    for fx_264, fy_264, rx_264, ry_264, fa_264 in r264_ur_bifeng_facets:
        cx_264 = fx_264 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_264 = float(np.clip(fy_264 + 0.044, 0.145, 0.215)) * float(H)
        ex_b264 = (xx - cx_264) / max(rx_264 * float(W), 2.0)
        ey_b264 = (yy - cy_base_264) / max(ry_264 * float(H), 2.0)
        f_base_264 = np.exp(-(ex_b264 * ex_b264 + ey_b264 * ey_b264)).astype(np.float32)
        w_b264 = (f_base_264 * ur_under_gate_264 * np.float32(fa_264))[..., None]
        canvas[:] = canvas * (1.0 - w_b264) + c_r264_ur_peri[None, None, :] * w_b264
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_264 = float(np.clip(fy_264 - 0.032, 0.060, 0.100)) * float(H)
        ex_r264 = (xx - (cx_264 - 2.4 * s)) / max(rx_264 * 0.85 * float(W), 2.0)
        ey_r264 = (yy - cy_rim_264) / max(ry_264 * 0.78 * float(H), 2.0)
        f_rim_264 = np.exp(-(ex_r264 * ex_r264 + ey_r264 * ey_r264)).astype(np.float32)
        w_r264 = (f_rim_264 * ur_top_gate_264 * np.float32(fa_264 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r264) + c_r264_ur_cream[None, None, :] * w_r264

    # Round 268: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r268_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r268_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_268 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_268 = (
        np.clip((ur_luma_268 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_268 = (
        np.clip((ur_luma_268 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_268 = (
        ur_cld_gate_268
        * np.clip((np.float32(0.748) - ur_luma_268) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r268_ur_bifeng_facets = (
        (0.686, 0.124, 0.078, 0.022, 0.036),
        (0.756, 0.110, 0.084, 0.024, 0.042),
        (0.826, 0.104, 0.086, 0.024, 0.042),
        (0.896, 0.112, 0.082, 0.022, 0.036),
        (0.954, 0.126, 0.074, 0.020, 0.034),
    )
    for fx_268, fy_268, rx_268, ry_268, fa_268 in r268_ur_bifeng_facets:
        cx_268 = fx_268 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_268 = float(np.clip(fy_268 + 0.044, 0.145, 0.215)) * float(H)
        ex_b268 = (xx - cx_268) / max(rx_268 * float(W), 2.0)
        ey_b268 = (yy - cy_base_268) / max(ry_268 * float(H), 2.0)
        f_base_268 = np.exp(-(ex_b268 * ex_b268 + ey_b268 * ey_b268)).astype(np.float32)
        w_b268 = (f_base_268 * ur_under_gate_268 * np.float32(fa_268))[..., None]
        canvas[:] = canvas * (1.0 - w_b268) + c_r268_ur_peri[None, None, :] * w_b268
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_268 = float(np.clip(fy_268 - 0.032, 0.060, 0.100)) * float(H)
        ex_r268 = (xx - (cx_268 - 2.4 * s)) / max(rx_268 * 0.85 * float(W), 2.0)
        ey_r268 = (yy - cy_rim_268) / max(ry_268 * 0.78 * float(H), 2.0)
        f_rim_268 = np.exp(-(ex_r268 * ex_r268 + ey_r268 * ey_r268)).astype(np.float32)
        w_r268 = (f_rim_268 * ur_top_gate_268 * np.float32(fa_268 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r268) + c_r268_ur_cream[None, None, :] * w_r268

    # Round 272: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r272_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r272_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_272 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_272 = (
        np.clip((ur_luma_272 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_272 = (
        np.clip((ur_luma_272 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_272 = (
        ur_cld_gate_272
        * np.clip((np.float32(0.748) - ur_luma_272) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r272_ur_bifeng_facets = (
        (0.688, 0.122, 0.078, 0.022, 0.036),
        (0.758, 0.108, 0.084, 0.024, 0.042),
        (0.828, 0.102, 0.086, 0.024, 0.042),
        (0.898, 0.110, 0.082, 0.022, 0.036),
        (0.952, 0.124, 0.074, 0.020, 0.034),
    )
    for fx_272, fy_272, rx_272, ry_272, fa_272 in r272_ur_bifeng_facets:
        cx_272 = fx_272 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_272 = float(np.clip(fy_272 + 0.044, 0.145, 0.215)) * float(H)
        ex_b272 = (xx - cx_272) / max(rx_272 * float(W), 2.0)
        ey_b272 = (yy - cy_base_272) / max(ry_272 * float(H), 2.0)
        f_base_272 = np.exp(-(ex_b272 * ex_b272 + ey_b272 * ey_b272)).astype(np.float32)
        w_b272 = (f_base_272 * ur_under_gate_272 * np.float32(fa_272))[..., None]
        canvas[:] = canvas * (1.0 - w_b272) + c_r272_ur_peri[None, None, :] * w_b272
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_272 = float(np.clip(fy_272 - 0.032, 0.060, 0.100)) * float(H)
        ex_r272 = (xx - (cx_272 - 2.4 * s)) / max(rx_272 * 0.85 * float(W), 2.0)
        ey_r272 = (yy - cy_rim_272) / max(ry_272 * 0.78 * float(H), 2.0)
        f_rim_272 = np.exp(-(ex_r272 * ex_r272 + ey_r272 * ey_r272)).astype(np.float32)
        w_r272 = (f_rim_272 * ur_top_gate_272 * np.float32(fa_272 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r272) + c_r272_ur_cream[None, None, :] * w_r272

    # Round 276: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r276_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r276_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_276 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_276 = (
        np.clip((ur_luma_276 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_276 = (
        np.clip((ur_luma_276 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_276 = (
        ur_cld_gate_276
        * np.clip((np.float32(0.748) - ur_luma_276) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r276_ur_bifeng_facets = (
        (0.690, 0.121, 0.078, 0.022, 0.036),
        (0.760, 0.107, 0.084, 0.024, 0.042),
        (0.830, 0.101, 0.086, 0.024, 0.042),
        (0.900, 0.109, 0.082, 0.022, 0.036),
        (0.954, 0.123, 0.074, 0.020, 0.034),
    )
    for fx_276, fy_276, rx_276, ry_276, fa_276 in r276_ur_bifeng_facets:
        cx_276 = fx_276 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_276 = float(np.clip(fy_276 + 0.044, 0.145, 0.215)) * float(H)
        ex_b276 = (xx - cx_276) / max(rx_276 * float(W), 2.0)
        ey_b276 = (yy - cy_base_276) / max(ry_276 * float(H), 2.0)
        f_base_276 = np.exp(-(ex_b276 * ex_b276 + ey_b276 * ey_b276)).astype(np.float32)
        w_b276 = (f_base_276 * ur_under_gate_276 * np.float32(fa_276))[..., None]
        canvas[:] = canvas * (1.0 - w_b276) + c_r276_ur_peri[None, None, :] * w_b276
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_276 = float(np.clip(fy_276 - 0.032, 0.060, 0.100)) * float(H)
        ex_r276 = (xx - (cx_276 - 2.4 * s)) / max(rx_276 * 0.85 * float(W), 2.0)
        ey_r276 = (yy - cy_rim_276) / max(ry_276 * 0.78 * float(H), 2.0)
        f_rim_276 = np.exp(-(ex_r276 * ex_r276 + ey_r276 * ey_r276)).astype(np.float32)
        w_r276 = (f_rim_276 * ur_top_gate_276 * np.float32(fa_276 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r276) + c_r276_ur_cream[None, None, :] * w_r276

    # Round 280: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r280_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r280_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_280 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_280 = (
        np.clip((ur_luma_280 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_280 = (
        np.clip((ur_luma_280 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_280 = (
        ur_cld_gate_280
        * np.clip((np.float32(0.748) - ur_luma_280) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r280_ur_bifeng_facets = (
        (0.692, 0.120, 0.078, 0.022, 0.036),
        (0.762, 0.106, 0.084, 0.024, 0.042),
        (0.832, 0.100, 0.086, 0.024, 0.042),
        (0.902, 0.108, 0.082, 0.022, 0.036),
        (0.956, 0.122, 0.074, 0.020, 0.034),
    )
    for fx_280, fy_280, rx_280, ry_280, fa_280 in r280_ur_bifeng_facets:
        cx_280 = fx_280 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_280 = float(np.clip(fy_280 + 0.044, 0.145, 0.215)) * float(H)
        ex_b280 = (xx - cx_280) / max(rx_280 * float(W), 2.0)
        ey_b280 = (yy - cy_base_280) / max(ry_280 * float(H), 2.0)
        f_base_280 = np.exp(-(ex_b280 * ex_b280 + ey_b280 * ey_b280)).astype(np.float32)
        w_b280 = (f_base_280 * ur_under_gate_280 * np.float32(fa_280))[..., None]
        canvas[:] = canvas * (1.0 - w_b280) + c_r280_ur_peri[None, None, :] * w_b280
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_280 = float(np.clip(fy_280 - 0.032, 0.060, 0.100)) * float(H)
        ex_r280 = (xx - (cx_280 - 2.4 * s)) / max(rx_280 * 0.85 * float(W), 2.0)
        ey_r280 = (yy - cy_rim_280) / max(ry_280 * 0.78 * float(H), 2.0)
        f_rim_280 = np.exp(-(ex_r280 * ex_r280 + ey_r280 * ey_r280)).astype(np.float32)
        w_r280 = (f_rim_280 * ur_top_gate_280 * np.float32(fa_280 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r280) + c_r280_ur_cream[None, None, :] * w_r280

    # Round 284: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r284_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r284_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_284 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_284 = (
        np.clip((ur_luma_284 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_284 = (
        np.clip((ur_luma_284 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_284 = (
        ur_cld_gate_284
        * np.clip((np.float32(0.748) - ur_luma_284) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r284_ur_bifeng_facets = (
        (0.694, 0.121, 0.078, 0.022, 0.036),
        (0.764, 0.107, 0.084, 0.024, 0.042),
        (0.834, 0.101, 0.086, 0.024, 0.042),
        (0.904, 0.109, 0.082, 0.022, 0.036),
        (0.958, 0.123, 0.074, 0.020, 0.034),
    )
    for fx_284, fy_284, rx_284, ry_284, fa_284 in r284_ur_bifeng_facets:
        cx_284 = fx_284 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_284 = float(np.clip(fy_284 + 0.044, 0.145, 0.215)) * float(H)
        ex_b284 = (xx - cx_284) / max(rx_284 * float(W), 2.0)
        ey_b284 = (yy - cy_base_284) / max(ry_284 * float(H), 2.0)
        f_base_284 = np.exp(-(ex_b284 * ex_b284 + ey_b284 * ey_b284)).astype(np.float32)
        w_b284 = (f_base_284 * ur_under_gate_284 * np.float32(fa_284))[..., None]
        canvas[:] = canvas * (1.0 - w_b284) + c_r284_ur_peri[None, None, :] * w_b284
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_284 = float(np.clip(fy_284 - 0.032, 0.060, 0.100)) * float(H)
        ex_r284 = (xx - (cx_284 - 2.4 * s)) / max(rx_284 * 0.85 * float(W), 2.0)
        ey_r284 = (yy - cy_rim_284) / max(ry_284 * 0.78 * float(H), 2.0)
        f_rim_284 = np.exp(-(ex_r284 * ex_r284 + ey_r284 * ey_r284)).astype(np.float32)
        w_r284 = (f_rim_284 * ur_top_gate_284 * np.float32(fa_284 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r284) + c_r284_ur_cream[None, None, :] * w_r284

    # Round 288: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r288_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r288_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_288 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_288 = (
        np.clip((ur_luma_288 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_288 = (
        np.clip((ur_luma_288 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_288 = (
        ur_cld_gate_288
        * np.clip((np.float32(0.748) - ur_luma_288) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r288_ur_bifeng_facets = (
        (0.696, 0.120, 0.078, 0.022, 0.036),
        (0.766, 0.106, 0.084, 0.024, 0.042),
        (0.836, 0.100, 0.086, 0.024, 0.042),
        (0.906, 0.108, 0.082, 0.022, 0.036),
        (0.960, 0.122, 0.074, 0.020, 0.034),
    )
    for fx_288, fy_288, rx_288, ry_288, fa_288 in r288_ur_bifeng_facets:
        cx_288 = fx_288 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_288 = float(np.clip(fy_288 + 0.044, 0.145, 0.215)) * float(H)
        ex_b288 = (xx - cx_288) / max(rx_288 * float(W), 2.0)
        ey_b288 = (yy - cy_base_288) / max(ry_288 * float(H), 2.0)
        f_base_288 = np.exp(-(ex_b288 * ex_b288 + ey_b288 * ey_b288)).astype(np.float32)
        w_b288 = (f_base_288 * ur_under_gate_288 * np.float32(fa_288))[..., None]
        canvas[:] = canvas * (1.0 - w_b288) + c_r288_ur_peri[None, None, :] * w_b288
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_288 = float(np.clip(fy_288 - 0.032, 0.060, 0.100)) * float(H)
        ex_r288 = (xx - (cx_288 - 2.4 * s)) / max(rx_288 * 0.85 * float(W), 2.0)
        ey_r288 = (yy - cy_rim_288) / max(ry_288 * 0.78 * float(H), 2.0)
        f_rim_288 = np.exp(-(ex_r288 * ex_r288 + ey_r288 * ey_r288)).astype(np.float32)
        w_r288 = (f_rim_288 * ur_top_gate_288 * np.float32(fa_288 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r288) + c_r288_ur_cream[None, None, :] * w_r288

    # Round 292: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r292_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r292_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_292 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_292 = (
        np.clip((ur_luma_292 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_292 = (
        np.clip((ur_luma_292 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_292 = (
        ur_cld_gate_292
        * np.clip((np.float32(0.748) - ur_luma_292) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r292_ur_bifeng_facets = (
        (0.697, 0.119, 0.078, 0.022, 0.036),
        (0.767, 0.105, 0.084, 0.024, 0.042),
        (0.837, 0.099, 0.086, 0.024, 0.042),
        (0.907, 0.107, 0.082, 0.022, 0.036),
        (0.961, 0.121, 0.074, 0.020, 0.034),
    )
    for fx_292, fy_292, rx_292, ry_292, fa_292 in r292_ur_bifeng_facets:
        cx_292 = fx_292 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_292 = float(np.clip(fy_292 + 0.044, 0.145, 0.215)) * float(H)
        ex_b292 = (xx - cx_292) / max(rx_292 * float(W), 2.0)
        ey_b292 = (yy - cy_base_292) / max(ry_292 * float(H), 2.0)
        f_base_292 = np.exp(-(ex_b292 * ex_b292 + ey_b292 * ey_b292)).astype(np.float32)
        w_b292 = (f_base_292 * ur_under_gate_292 * np.float32(fa_292))[..., None]
        canvas[:] = canvas * (1.0 - w_b292) + c_r292_ur_peri[None, None, :] * w_b292
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_292 = float(np.clip(fy_292 - 0.032, 0.060, 0.100)) * float(H)
        ex_r292 = (xx - (cx_292 - 2.4 * s)) / max(rx_292 * 0.85 * float(W), 2.0)
        ey_r292 = (yy - cy_rim_292) / max(ry_292 * 0.78 * float(H), 2.0)
        f_rim_292 = np.exp(-(ex_r292 * ex_r292 + ey_r292 * ey_r292)).astype(np.float32)
        w_r292 = (f_rim_292 * ur_top_gate_292 * np.float32(fa_292 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r292) + c_r292_ur_cream[None, None, :] * w_r292

    # Round 296: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r296_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r296_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_296 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_296 = (
        np.clip((ur_luma_296 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_296 = (
        np.clip((ur_luma_296 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_296 = (
        ur_cld_gate_296
        * np.clip((np.float32(0.748) - ur_luma_296) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r296_ur_bifeng_facets = (
        (0.699, 0.118, 0.078, 0.022, 0.036),
        (0.769, 0.104, 0.084, 0.024, 0.042),
        (0.839, 0.098, 0.086, 0.024, 0.042),
        (0.909, 0.106, 0.082, 0.022, 0.036),
        (0.963, 0.120, 0.074, 0.020, 0.034),
    )
    for fx_296, fy_296, rx_296, ry_296, fa_296 in r296_ur_bifeng_facets:
        cx_296 = fx_296 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_296 = float(np.clip(fy_296 + 0.044, 0.145, 0.215)) * float(H)
        ex_b296 = (xx - cx_296) / max(rx_296 * float(W), 2.0)
        ey_b296 = (yy - cy_base_296) / max(ry_296 * float(H), 2.0)
        f_base_296 = np.exp(-(ex_b296 * ex_b296 + ey_b296 * ey_b296)).astype(np.float32)
        w_b296 = (f_base_296 * ur_under_gate_296 * np.float32(fa_296))[..., None]
        canvas[:] = canvas * (1.0 - w_b296) + c_r296_ur_peri[None, None, :] * w_b296
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_296 = float(np.clip(fy_296 - 0.032, 0.060, 0.100)) * float(H)
        ex_r296 = (xx - (cx_296 - 2.4 * s)) / max(rx_296 * 0.85 * float(W), 2.0)
        ey_r296 = (yy - cy_rim_296) / max(ry_296 * 0.78 * float(H), 2.0)
        f_rim_296 = np.exp(-(ex_r296 * ex_r296 + ey_r296 * ey_r296)).astype(np.float32)
        w_r296 = (f_rim_296 * ur_top_gate_296 * np.float32(fa_296 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r296) + c_r296_ur_cream[None, None, :] * w_r296

    # Round 300: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r300_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r300_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_300 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_300 = (
        np.clip((ur_luma_300 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_300 = (
        np.clip((ur_luma_300 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_300 = (
        ur_cld_gate_300
        * np.clip((np.float32(0.748) - ur_luma_300) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r300_ur_bifeng_facets = (
        (0.701, 0.117, 0.078, 0.022, 0.036),
        (0.771, 0.103, 0.084, 0.024, 0.042),
        (0.841, 0.097, 0.086, 0.024, 0.042),
        (0.911, 0.105, 0.082, 0.022, 0.036),
        (0.965, 0.119, 0.074, 0.020, 0.034),
    )
    for fx_300, fy_300, rx_300, ry_300, fa_300 in r300_ur_bifeng_facets:
        cx_300 = fx_300 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_300 = float(np.clip(fy_300 + 0.044, 0.145, 0.215)) * float(H)
        ex_b300 = (xx - cx_300) / max(rx_300 * float(W), 2.0)
        ey_b300 = (yy - cy_base_300) / max(ry_300 * float(H), 2.0)
        f_base_300 = np.exp(-(ex_b300 * ex_b300 + ey_b300 * ey_b300)).astype(np.float32)
        w_b300 = (f_base_300 * ur_under_gate_300 * np.float32(fa_300))[..., None]
        canvas[:] = canvas * (1.0 - w_b300) + c_r300_ur_peri[None, None, :] * w_b300
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_300 = float(np.clip(fy_300 - 0.032, 0.060, 0.100)) * float(H)
        ex_r300 = (xx - (cx_300 - 2.4 * s)) / max(rx_300 * 0.85 * float(W), 2.0)
        ey_r300 = (yy - cy_rim_300) / max(ry_300 * 0.78 * float(H), 2.0)
        f_rim_300 = np.exp(-(ex_r300 * ex_r300 + ey_r300 * ey_r300)).astype(np.float32)
        w_r300 = (f_rim_300 * ur_top_gate_300 * np.float32(fa_300 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r300) + c_r300_ur_cream[None, None, :] * w_r300

    # Round 304: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r304_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r304_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_304 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_304 = (
        np.clip((ur_luma_304 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_304 = (
        np.clip((ur_luma_304 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_304 = (
        ur_cld_gate_304
        * np.clip((np.float32(0.748) - ur_luma_304) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r304_ur_bifeng_facets = (
        (0.703, 0.116, 0.078, 0.022, 0.036),
        (0.773, 0.102, 0.084, 0.024, 0.042),
        (0.843, 0.096, 0.086, 0.024, 0.042),
        (0.913, 0.104, 0.082, 0.022, 0.036),
        (0.967, 0.118, 0.074, 0.020, 0.034),
    )
    for fx_304, fy_304, rx_304, ry_304, fa_304 in r304_ur_bifeng_facets:
        cx_304 = fx_304 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_304 = float(np.clip(fy_304 + 0.044, 0.145, 0.215)) * float(H)
        ex_b304 = (xx - cx_304) / max(rx_304 * float(W), 2.0)
        ey_b304 = (yy - cy_base_304) / max(ry_304 * float(H), 2.0)
        f_base_304 = np.exp(-(ex_b304 * ex_b304 + ey_b304 * ey_b304)).astype(np.float32)
        w_b304 = (f_base_304 * ur_under_gate_304 * np.float32(fa_304))[..., None]
        canvas[:] = canvas * (1.0 - w_b304) + c_r304_ur_peri[None, None, :] * w_b304
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_304 = float(np.clip(fy_304 - 0.032, 0.060, 0.100)) * float(H)
        ex_r304 = (xx - (cx_304 - 2.4 * s)) / max(rx_304 * 0.85 * float(W), 2.0)
        ey_r304 = (yy - cy_rim_304) / max(ry_304 * 0.78 * float(H), 2.0)
        f_rim_304 = np.exp(-(ex_r304 * ex_r304 + ey_r304 * ey_r304)).astype(np.float32)
        w_r304 = (f_rim_304 * ur_top_gate_304 * np.float32(fa_304 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r304) + c_r304_ur_cream[None, None, :] * w_r304

    # Round 308: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r308_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r308_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_308 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_308 = (
        np.clip((ur_luma_308 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_308 = (
        np.clip((ur_luma_308 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_308 = (
        ur_cld_gate_308
        * np.clip((np.float32(0.748) - ur_luma_308) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r308_ur_bifeng_facets = (
        (0.705, 0.115, 0.078, 0.022, 0.036),
        (0.775, 0.101, 0.084, 0.024, 0.042),
        (0.845, 0.095, 0.086, 0.024, 0.042),
        (0.915, 0.103, 0.082, 0.022, 0.036),
        (0.969, 0.117, 0.074, 0.020, 0.034),
    )
    for fx_308, fy_308, rx_308, ry_308, fa_308 in r308_ur_bifeng_facets:
        cx_308 = fx_308 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_308 = float(np.clip(fy_308 + 0.044, 0.145, 0.215)) * float(H)
        ex_b308 = (xx - cx_308) / max(rx_308 * float(W), 2.0)
        ey_b308 = (yy - cy_base_308) / max(ry_308 * float(H), 2.0)
        f_base_308 = np.exp(-(ex_b308 * ex_b308 + ey_b308 * ey_b308)).astype(np.float32)
        w_b308 = (f_base_308 * ur_under_gate_308 * np.float32(fa_308))[..., None]
        canvas[:] = canvas * (1.0 - w_b308) + c_r308_ur_peri[None, None, :] * w_b308
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_308 = float(np.clip(fy_308 - 0.032, 0.060, 0.100)) * float(H)
        ex_r308 = (xx - (cx_308 - 2.4 * s)) / max(rx_308 * 0.85 * float(W), 2.0)
        ey_r308 = (yy - cy_rim_308) / max(ry_308 * 0.78 * float(H), 2.0)
        f_rim_308 = np.exp(-(ex_r308 * ex_r308 + ey_r308 * ey_r308)).astype(np.float32)
        w_r308 = (f_rim_308 * ur_top_gate_308 * np.float32(fa_308 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r308) + c_r308_ur_cream[None, None, :] * w_r308

    # Round 312: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r312_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r312_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_312 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_312 = (
        np.clip((ur_luma_312 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_312 = (
        np.clip((ur_luma_312 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_312 = (
        ur_cld_gate_312
        * np.clip((np.float32(0.748) - ur_luma_312) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r312_ur_bifeng_facets = (
        (0.707, 0.114, 0.078, 0.022, 0.036),
        (0.777, 0.100, 0.084, 0.024, 0.042),
        (0.847, 0.094, 0.086, 0.024, 0.042),
        (0.917, 0.102, 0.082, 0.022, 0.036),
        (0.971, 0.116, 0.074, 0.020, 0.034),
    )
    for fx_312, fy_312, rx_312, ry_312, fa_312 in r312_ur_bifeng_facets:
        cx_312 = fx_312 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_312 = float(np.clip(fy_312 + 0.044, 0.145, 0.215)) * float(H)
        ex_b312 = (xx - cx_312) / max(rx_312 * float(W), 2.0)
        ey_b312 = (yy - cy_base_312) / max(ry_312 * float(H), 2.0)
        f_base_312 = np.exp(-(ex_b312 * ex_b312 + ey_b312 * ey_b312)).astype(np.float32)
        w_b312 = (f_base_312 * ur_under_gate_312 * np.float32(fa_312))[..., None]
        canvas[:] = canvas * (1.0 - w_b312) + c_r312_ur_peri[None, None, :] * w_b312
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_312 = float(np.clip(fy_312 - 0.032, 0.060, 0.100)) * float(H)
        ex_r312 = (xx - (cx_312 - 2.4 * s)) / max(rx_312 * 0.85 * float(W), 2.0)
        ey_r312 = (yy - cy_rim_312) / max(ry_312 * 0.78 * float(H), 2.0)
        f_rim_312 = np.exp(-(ex_r312 * ex_r312 + ey_r312 * ey_r312)).astype(np.float32)
        w_r312 = (f_rim_312 * ur_top_gate_312 * np.float32(fa_312 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r312) + c_r312_ur_cream[None, None, :] * w_r312

    # Round 316: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r316_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r316_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_316 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_316 = (
        np.clip((ur_luma_316 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_316 = (
        np.clip((ur_luma_316 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_316 = (
        ur_cld_gate_316
        * np.clip((np.float32(0.748) - ur_luma_316) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r316_ur_bifeng_facets = (
        (0.709, 0.113, 0.078, 0.022, 0.036),
        (0.779, 0.099, 0.084, 0.024, 0.042),
        (0.849, 0.093, 0.086, 0.024, 0.042),
        (0.919, 0.101, 0.082, 0.022, 0.036),
        (0.973, 0.115, 0.074, 0.020, 0.034),
    )
    for fx_316, fy_316, rx_316, ry_316, fa_316 in r316_ur_bifeng_facets:
        cx_316 = fx_316 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_316 = float(np.clip(fy_316 + 0.044, 0.145, 0.215)) * float(H)
        ex_b316 = (xx - cx_316) / max(rx_316 * float(W), 2.0)
        ey_b316 = (yy - cy_base_316) / max(ry_316 * float(H), 2.0)
        f_base_316 = np.exp(-(ex_b316 * ex_b316 + ey_b316 * ey_b316)).astype(np.float32)
        w_b316 = (f_base_316 * ur_under_gate_316 * np.float32(fa_316))[..., None]
        canvas[:] = canvas * (1.0 - w_b316) + c_r316_ur_peri[None, None, :] * w_b316
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_316 = float(np.clip(fy_316 - 0.032, 0.060, 0.100)) * float(H)
        ex_r316 = (xx - (cx_316 - 2.4 * s)) / max(rx_316 * 0.85 * float(W), 2.0)
        ey_r316 = (yy - cy_rim_316) / max(ry_316 * 0.78 * float(H), 2.0)
        f_rim_316 = np.exp(-(ex_r316 * ex_r316 + ey_r316 * ey_r316)).astype(np.float32)
        w_r316 = (f_rim_316 * ur_top_gate_316 * np.float32(fa_316 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r316) + c_r316_ur_cream[None, None, :] * w_r316

    # Round 320: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r320_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r320_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_320 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_320 = (
        np.clip((ur_luma_320 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_320 = (
        np.clip((ur_luma_320 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_320 = (
        ur_cld_gate_320
        * np.clip((np.float32(0.748) - ur_luma_320) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r320_ur_bifeng_facets = (
        (0.711, 0.112, 0.078, 0.022, 0.036),
        (0.781, 0.098, 0.084, 0.024, 0.042),
        (0.851, 0.092, 0.086, 0.024, 0.042),
        (0.921, 0.100, 0.082, 0.022, 0.036),
        (0.975, 0.114, 0.074, 0.020, 0.034),
    )
    for fx_320, fy_320, rx_320, ry_320, fa_320 in r320_ur_bifeng_facets:
        cx_320 = fx_320 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_320 = float(np.clip(fy_320 + 0.044, 0.145, 0.215)) * float(H)
        ex_b320 = (xx - cx_320) / max(rx_320 * float(W), 2.0)
        ey_b320 = (yy - cy_base_320) / max(ry_320 * float(H), 2.0)
        f_base_320 = np.exp(-(ex_b320 * ex_b320 + ey_b320 * ey_b320)).astype(np.float32)
        w_b320 = (f_base_320 * ur_under_gate_320 * np.float32(fa_320))[..., None]
        canvas[:] = canvas * (1.0 - w_b320) + c_r320_ur_peri[None, None, :] * w_b320
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_320 = float(np.clip(fy_320 - 0.032, 0.060, 0.100)) * float(H)
        ex_r320 = (xx - (cx_320 - 2.4 * s)) / max(rx_320 * 0.85 * float(W), 2.0)
        ey_r320 = (yy - cy_rim_320) / max(ry_320 * 0.78 * float(H), 2.0)
        f_rim_320 = np.exp(-(ex_r320 * ex_r320 + ey_r320 * ey_r320)).astype(np.float32)
        w_r320 = (f_rim_320 * ur_top_gate_320 * np.float32(fa_320 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r320) + c_r320_ur_cream[None, None, :] * w_r320

    # Round 324: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r324_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r324_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_324 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_324 = (
        np.clip((ur_luma_324 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_324 = (
        np.clip((ur_luma_324 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_324 = (
        ur_cld_gate_324
        * np.clip((np.float32(0.748) - ur_luma_324) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r324_ur_bifeng_facets = (
        (0.713, 0.111, 0.078, 0.022, 0.036),
        (0.783, 0.097, 0.084, 0.024, 0.042),
        (0.853, 0.091, 0.086, 0.024, 0.042),
        (0.923, 0.099, 0.082, 0.022, 0.036),
        (0.977, 0.113, 0.074, 0.020, 0.034),
    )
    for fx_324, fy_324, rx_324, ry_324, fa_324 in r324_ur_bifeng_facets:
        cx_324 = fx_324 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_324 = float(np.clip(fy_324 + 0.044, 0.145, 0.215)) * float(H)
        ex_b324 = (xx - cx_324) / max(rx_324 * float(W), 2.0)
        ey_b324 = (yy - cy_base_324) / max(ry_324 * float(H), 2.0)
        f_base_324 = np.exp(-(ex_b324 * ex_b324 + ey_b324 * ey_b324)).astype(np.float32)
        w_b324 = (f_base_324 * ur_under_gate_324 * np.float32(fa_324))[..., None]
        canvas[:] = canvas * (1.0 - w_b324) + c_r324_ur_peri[None, None, :] * w_b324
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_324 = float(np.clip(fy_324 - 0.032, 0.060, 0.100)) * float(H)
        ex_r324 = (xx - (cx_324 - 2.4 * s)) / max(rx_324 * 0.85 * float(W), 2.0)
        ey_r324 = (yy - cy_rim_324) / max(ry_324 * 0.78 * float(H), 2.0)
        f_rim_324 = np.exp(-(ex_r324 * ex_r324 + ey_r324 * ey_r324)).astype(np.float32)
        w_r324 = (f_rim_324 * ur_top_gate_324 * np.float32(fa_324 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r324) + c_r324_ur_cream[None, None, :] * w_r324

    # Round 328: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r328_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r328_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_328 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_328 = (
        np.clip((ur_luma_328 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_328 = (
        np.clip((ur_luma_328 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_328 = (
        ur_cld_gate_328
        * np.clip((np.float32(0.748) - ur_luma_328) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r328_ur_bifeng_facets = (
        (0.715, 0.111, 0.078, 0.022, 0.036),
        (0.785, 0.097, 0.084, 0.024, 0.042),
        (0.855, 0.091, 0.086, 0.024, 0.042),
        (0.925, 0.099, 0.082, 0.022, 0.036),
        (0.979, 0.113, 0.074, 0.020, 0.034),
    )
    for fx_328, fy_328, rx_328, ry_328, fa_328 in r328_ur_bifeng_facets:
        cx_328 = fx_328 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_328 = float(np.clip(fy_328 + 0.044, 0.145, 0.215)) * float(H)
        ex_b328 = (xx - cx_328) / max(rx_328 * float(W), 2.0)
        ey_b328 = (yy - cy_base_328) / max(ry_328 * float(H), 2.0)
        f_base_328 = np.exp(-(ex_b328 * ex_b328 + ey_b328 * ey_b328)).astype(np.float32)
        w_b328 = (f_base_328 * ur_under_gate_328 * np.float32(fa_328))[..., None]
        canvas[:] = canvas * (1.0 - w_b328) + c_r328_ur_peri[None, None, :] * w_b328
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_328 = float(np.clip(fy_328 - 0.032, 0.060, 0.100)) * float(H)
        ex_r328 = (xx - (cx_328 - 2.4 * s)) / max(rx_328 * 0.85 * float(W), 2.0)
        ey_r328 = (yy - cy_rim_328) / max(ry_328 * 0.78 * float(H), 2.0)
        f_rim_328 = np.exp(-(ex_r328 * ex_r328 + ey_r328 * ey_r328)).astype(np.float32)
        w_r328 = (f_rim_328 * ur_top_gate_328 * np.float32(fa_328 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r328) + c_r328_ur_cream[None, None, :] * w_r328

    # Round 332: 5 crisp warm-cream (#FAF5E6) calligraphic `笔锋` sunlit top rims over 5 soft periwinkle
    # (#96ACC8, hue 213.6 deg > 203.0 deg, 0% cyan_teal) flat undersides on the upper-right cumulus bank
    # (x in [0.64, 0.96], y in [0.06, 0.22], locked to dx_ur & cleanly gated after Cloud 3 to preserve max_row_flips <= 8 & exact 0.0 hold!)
    c_r332_ur_cream = np.array([0.980, 0.961, 0.902], dtype=np.float32)  # #FAF5E6 crisp warm-cream UR `笔锋` sunlit top rim
    c_r332_ur_peri  = np.array([0.588, 0.675, 0.784], dtype=np.float32)  # #96ACC8 soft periwinkle UR flat underside
    ur_luma_332 = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    ur_cld_gate_332 = (
        np.clip((ur_luma_332 - np.float32(0.68)) / np.float32(0.08), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_top_gate_332 = (
        np.clip((ur_luma_332 - np.float32(0.875)) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((sky_only_mask - np.float32(0.45)) / np.float32(0.25), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.098) - yy / float(H)) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    ur_under_gate_332 = (
        ur_cld_gate_332
        * np.clip((np.float32(0.748) - ur_luma_332) / np.float32(0.025), np.float32(0.0), np.float32(1.0))
        * np.clip((yy / float(H) - np.float32(0.148)) / np.float32(0.016), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)
    r332_ur_bifeng_facets = (
        (0.717, 0.110, 0.078, 0.022, 0.036),
        (0.787, 0.096, 0.084, 0.024, 0.042),
        (0.857, 0.090, 0.086, 0.024, 0.042),
        (0.927, 0.098, 0.082, 0.022, 0.036),
        (0.981, 0.112, 0.074, 0.020, 0.034),
    )
    for fx_332, fy_332, rx_332, ry_332, fa_332 in r332_ur_bifeng_facets:
        cx_332 = fx_332 * float(W) + dx_ur
        # Soft periwinkle flat underside
        cy_base_332 = float(np.clip(fy_332 + 0.044, 0.145, 0.215)) * float(H)
        ex_b332 = (xx - cx_332) / max(rx_332 * float(W), 2.0)
        ey_b332 = (yy - cy_base_332) / max(ry_332 * float(H), 2.0)
        f_base_332 = np.exp(-(ex_b332 * ex_b332 + ey_b332 * ey_b332)).astype(np.float32)
        w_b332 = (f_base_332 * ur_under_gate_332 * np.float32(fa_332))[..., None]
        canvas[:] = canvas * (1.0 - w_b332) + c_r332_ur_peri[None, None, :] * w_b332
        # Crisp warm-cream calligraphic `笔锋` sunlit top rim directly above
        cy_rim_332 = float(np.clip(fy_332 - 0.032, 0.060, 0.100)) * float(H)
        ex_r332 = (xx - (cx_332 - 2.4 * s)) / max(rx_332 * 0.85 * float(W), 2.0)
        ey_r332 = (yy - cy_rim_332) / max(ry_332 * 0.78 * float(H), 2.0)
        f_rim_332 = np.exp(-(ex_r332 * ex_r332 + ey_r332 * ey_r332)).astype(np.float32)
        w_r332 = (f_rim_332 * ur_top_gate_332 * np.float32(fa_332 * 1.15))[..., None]
        canvas[:] = canvas * (1.0 - w_r332) + c_r332_ur_cream[None, None, :] * w_r332


def build_amy_reclining_anime_masks(W: int, H: int) -> dict:
    """Round 24: Build graceful sculpted reclining anime silhouette masks for Amy in Shot `05-03a`.

    Replaces `main`'s primitive geometric white capsule/pill + circle head with an anatomically
    expressive anime silhouette lying serenely in the meadow looking up at the summer sky:
      - Draped cream-white linen dress (`dress_mask`): relaxed skirt hem nestled in grass,
        soft waist taper (distinctly narrower than hip & chest), gentle shoulder/chest rise,
        open scoop neckline, and subtle sunlit upper-arm/sleeve contour (`sleeve_mask`).
      - Slender sunlit neck (`neck_mask`) connecting shoulder/collarbone to jawline.
      - Sculpted tilted-back anime profile/three-quarter head (`head_skin_mask`) with subtle
        brow, nose tip, soft lips/chin, soft jawline, and unobstructed sunlit cheek covering
        `u in [0.60, 0.68], v in [0.71, 0.81]`.
      - Flowing dark-indigo hair (`hair_mask`) curving organically around the crown and spilling
        softly into the meadow behind her head.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / max(float(W), 1.0)
    v = yy / max(float(H), 1.0)

    # 1) Draped cream-white linen dress contour (u in [0.078, 0.570]):
    #    Round 27 + Round 59 + Round 69: Lifted subtly (~3.8% higher in frame) with a cleaner, natural
    #    head-neck-shoulder silhouette (removing pinched white-blob shoulder edge at 200% macro!).
    v_lift = 0.0
    recline_rise = 0.052 * np.clip((u - 0.34) / 0.230, 0.0, 1.0)
    v_top_dress = (
        0.736 + v_lift
        - recline_rise                                  # smooth ~14 deg natural reclining upper-torso upward slope
        + 0.056 * np.exp(-((u - 0.095) / 0.092) ** 2)   # elongated skirt hem draping softly into meadow grass
        - 0.016 * np.exp(-((u - 0.255) / 0.096) ** 2)   # gentle hip drape crest
        + 0.014 * np.exp(-((u - 0.390) / 0.082) ** 2)   # sleek smoothed waist contour (zero harsh pinch!)
        - 0.022 * np.exp(-((u - 0.502) / 0.095) ** 2)   # smooth continuous sunlit chest/shoulder drape
        + 0.022 * np.exp(-((u - 0.572) / 0.040) ** 2)   # smooth sloped shoulder into collarbone neckline
        + 0.004 * np.sin(u * 38.0 + 0.5)                # subtle organic linen drape undulation
    )
    v_bot_dress = (
        0.964 + v_lift
        - 0.52 * recline_rise                           # underside follows the gentle reclining torso lift
        + 0.028 * np.exp(-((u - 0.28) / 0.20) ** 2)
        - 0.054 * np.exp(-((u - 0.586) / 0.058) ** 2)   # tapers smoothly up toward under-shoulder/back
        - 0.030 * np.exp(-((u - 0.078) / 0.058) ** 2)   # soft tapered left hem corner
    )
    in_dress_u = (u >= 0.078) & (u <= 0.570)
    cap_l = np.clip((u - 0.078) / 0.048, 0.0, 1.0)
    cap_r = np.clip((0.570 - u) / 0.030, 0.0, 1.0)
    v_mid_d = 0.5 * (v_top_dress + v_bot_dress)
    v_half_d = 0.5 * np.maximum(0.01, v_bot_dress - v_top_dress) * np.sqrt(np.minimum(cap_l, cap_r))
    dress_mask = in_dress_u & (np.abs(v - v_mid_d) <= v_half_d)

    # Round 69 + Round 70: Smooth, organically rounded shoulder and curved scoop-collar contour
    # (ZERO hard vertical `u <= 0.570` / `v >= 0.824` L-step clipping lines! Blends seamlessly via a
    # softly shadowed rose-peach neck into Amy's tilted oval head at 200% macro!)
    ang_arm = math.radians(-8.0)
    ca_a, sa_a = math.cos(ang_arm), math.sin(ang_arm)
    au = (u - 0.464) * ca_a + (v - (0.824 + v_lift)) * sa_a
    av = -(u - 0.464) * sa_a + (v - (0.824 + v_lift)) * ca_a
    sleeve_mask = ((au / 0.104) ** 2 + (av / 0.062) ** 2) <= 1.0
    # Smooth rounded shoulder dome (no vertical wall cutoff; flows seamlessly into scoop collar with zero green gap!)
    ang_col = math.radians(-20.0)
    ca_c, sa_c = math.cos(ang_col), math.sin(ang_col)
    cu_c = (u - 0.548) * ca_c + (v - (0.790 + v_lift)) * sa_c
    cv_c = -(u - 0.548) * sa_c + (v - (0.790 + v_lift)) * ca_c
    shoulder_rounded = ((cu_c / 0.060) ** 2 + (cv_c / 0.074) ** 2) <= 1.0
    # Softly curved lower-back shoulder cradle (no hard horizontal/vertical L-step!)
    ang_cr = math.radians(14.0)
    ca_cr, sa_cr = math.cos(ang_cr), math.sin(ang_cr)
    cru = (u - 0.556) * ca_cr + (v - (0.836 + v_lift)) * sa_cr
    crv = -(u - 0.556) * sa_cr + (v - (0.836 + v_lift)) * ca_cr
    shoulder_lower_arc = ((cru / 0.036) ** 2 + (crv / 0.038) ** 2) <= 1.0
    # Round 70 + Round 71: Smooth curved concave scoop-collar neckline opening strictly inside the tucked
    # warm-peach neck bridge (u >= 0.572, v >= 0.789 -> ZERO green grass gap AND zero protruding neck tab!)
    ang_sc = math.radians(18.0)
    ca_sc, sa_sc = math.cos(ang_sc), math.sin(ang_sc)
    scu = (u - 0.592) * ca_sc + (v - (0.812 + v_lift)) * sa_sc
    scv = -(u - 0.592) * sa_sc + (v - (0.812 + v_lift)) * ca_sc
    scoop_collar_opening = (
        (((scu / 0.024) ** 2 + (scv / 0.032) ** 2) <= 1.0)
        & (u >= 0.572) & (u <= 0.626) & (v >= 0.789)
    )
    dress_mask = (dress_mask | sleeve_mask | shoulder_rounded | shoulder_lower_arc) & (~scoop_collar_opening)

    # 2+3) Round 27 + Round 59 + Round 69: Gently lifted serene upturned oval head (~24 deg upturned tilt)
    #      resting naturally into flowing dark indigo-slate hair (sunlit face 100% unobstructed!)
    aspect_wh = float(W) / max(float(H), 1.0)
    u_hc, v_hc = 0.654, 0.728 + v_lift
    ang_head = math.radians(24.0)  # ~24 deg upturned tilt looking gently toward the summer sky
    ca_h, sa_h = math.cos(ang_head), math.sin(ang_head)
    du_p = (u - u_hc) * aspect_wh
    dv_p = v - v_hc
    lu_h = du_p * ca_h + dv_p * sa_h       # chin (-ra) -> crown (+ra)
    lv_h = -du_p * sa_h + dv_p * ca_h      # sky-facing cheek/brow (-rb) -> soft rounded jaw (+rb)
    ra_h = 0.138
    rb_h = 0.105
    # Smooth C-infinity egg taper gently narrowing toward chin (lu_h < 0) with zero spikes or bumps
    chin_t = np.clip(-lu_h / ra_h, 0.0, 1.0)
    rb_eff = rb_h * (1.0 - 0.10 * (chin_t ** 1.6))
    head_all = ((lu_h / ra_h) ** 2 + (lv_h / np.maximum(rb_eff, 1e-4)) ** 2) <= 1.0

    # Round 70 + Round 71: Organically curved warm-peach neck bridge seamlessly connecting the rounded
    # white dress scoop collar directly into Amy's tilted oval jawline & dark hair (ZERO green grass gap,
    # tucked span in [0.030, 0.056], u_min >= 0.572, and zero pixels above v=0.788!)
    ang_nk = math.radians(-14.0)
    ca_n, sa_n = math.cos(ang_nk), math.sin(ang_nk)
    nu = (u - 0.594) * ca_n + (v - (0.812 + v_lift)) * sa_n
    nv = -(u - 0.594) * sa_n + (v - (0.812 + v_lift)) * ca_n
    neck_mask = (
        (((nu / 0.038) ** 2 + (nv / 0.042) ** 2) <= 1.0)
        | scoop_collar_opening
    ) & (u >= 0.572) & (u <= 0.626) & (v >= 0.789) & (v <= (0.862 + v_lift))

    # 4) Flowing dark-indigo hair: fuller wrap around BOTH upper-right crown & lower-right underside resting in tall grass
    hv_hair = np.clip((v - (0.632 + v_lift)) / 0.245, 0.0, 1.0)
    u_hairline = (
        0.706
        - 0.026 * np.exp(-((hv_hair - 0.14) / 0.19) ** 2)   # soft sweeping forehead bang
        + 0.014 * np.exp(-((hv_hair - 0.48) / 0.17) ** 2)   # open temple/cheek reveal (100% clear cheek!)
        - 0.024 * np.exp(-((hv_hair - 0.86) / 0.22) ** 2)   # soft cheek-side hair lock
        + 0.003 * np.sin(hv_hair * 12.0 + 0.4)
    )
    signed_hair_dist = ((u - u_hairline) * float(W)).astype(np.float32)

    # Round 77 + Round 99 + Round 132: Refined dark indigo-charcoal bob silhouette — gently tapered on the
    # lower-right so it nestles organically into the tall golden-olive/sage grass rather than looking overly bulky!
    hair_crown = (((u - 0.744) / 0.098) ** 2 + ((v - (0.734 + v_lift)) / 0.128) ** 2) <= 1.0
    hair_spill_upper = (((u - 0.802) / 0.090) ** 2 + ((v - (0.762 + v_lift)) / 0.084) ** 2) <= 1.0
    hair_spill_lower = (((u - 0.808) / 0.082) ** 2 + ((v - (0.838 + v_lift)) / 0.066) ** 2) <= 1.0
    hair_under_wrap  = (((u - 0.734) / 0.082) ** 2 + ((v - (0.848 + v_lift)) / 0.058) ** 2) <= 1.0
    hair_mask = (
        (head_all & (signed_hair_dist >= 0.0))
        | (hair_crown & (signed_hair_dist >= 0.0))
        | hair_spill_upper
        | hair_spill_lower
        | (hair_under_wrap & (signed_hair_dist >= -10.0))
    )

    # Clean non-overlapping anatomical regions (hair > head_skin > dress scoop collar > tucked neck)
    head_skin_mask = head_all & (~hair_mask)
    dress_clean = dress_mask & (~head_skin_mask) & (~hair_mask)
    neck_clean = neck_mask & (~head_skin_mask) & (~hair_mask) & (~dress_clean)
    char_mask = dress_clean | neck_clean | head_skin_mask | hair_mask

    # Compute column-wise vertical thickness for geometry audit (waist taper & slender neck verification)
    return {
        "char_mask": char_mask,
        "dress_mask": dress_clean,
        "sleeve_mask": sleeve_mask & dress_clean,
        "neck_mask": neck_clean,
        "head_skin_mask": head_skin_mask,
        "hair_mask": hair_mask,
        "signed_hair_dist": signed_hair_dist,
    }


def _paint_amy_placeholder(canvas: np.ndarray, base_rgb: np.ndarray, char_mask: np.ndarray,
                           sky: dict, brushes: dict, draw_curved_stroke, t_8fps: float = 0.0):
    """Round 24: Graceful Anime Reclining Silhouette & Sculpted Gouache Character Pass for Shot `05-03a`.

    Replaces `main`'s geometric white capsule/pill + circle head with:
      - Sculpted tilted-back anime profile/3/4 head with soft chin/jawline, serene closed eyelash,
        warm sunlit cream-peach cheek (`#F5D5BC`) and subtle warm rose-peach shadow (`#DFB296`)
        along the slender sunlit neck & collarbone (100% unobstructed by grass!).
      - Flowing dark-indigo/charcoal hair (`#1A2236`-`#28324C`) curving organically around the crown
        and spilling softly into the meadow behind her head with sunlit rim-strands and on-2s wisps.
      - Naturally draped cream-white linen dress (`#FAF6EC`) with gentle shoulder/chest rise,
        soft waist taper, relaxed skirt hem, subtle sunlit sleeve/arm contour, and broad cool
        periwinkle-lavender cloth shadow planes (`#B8C4DC`-`#CED8EA`).
    """
    H, W, _ = canvas.shape
    s = float(H) / 720.0

    # Build Round 24 graceful reclining anime silhouette masks
    am = build_amy_reclining_anime_masks(W, H)
    anime_mask = am["char_mask"]
    ys, xs = np.where(anime_mask)
    if len(xs) < 20:
        return
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    # 1) Grounded cool olive-moss hollow contact shadow cradling the underside of the reclining silhouette
    #    (sunlit upper side above neck/shoulder stays bright golden-olive meadow!)
    sh_col = (_C_MOSS_MID * 0.72 + pal.MOON_BLUE * 0.20).astype(np.float32)
    pad = int(round(20 * s))
    sy0, sy1 = max(0, by0 - pad), min(H, by1 + pad)
    sx0, sx1 = max(0, bx0 - pad), min(W, bx1 + pad)
    sub_m = anime_mask[sy0:sy1, sx0:sx1]
    dil = np.zeros_like(sub_m, dtype=np.float32)
    dy_s = int(round(5 * s))
    dx_s = int(round(4 * s))
    for dy in (-2 * dy_s, -dy_s, 0, dy_s, 2 * dy_s):
        for dx in (-2 * dx_s, -dx_s, 0, dx_s, 2 * dx_s):
            oy = dy + int(round(4 * s))
            ox = dx + int(round(2 * s))
            r0 = max(0, -oy); r1 = sub_m.shape[0] - max(0, oy)
            c0 = max(0, -ox); c1 = sub_m.shape[1] - max(0, ox)
            dr0 = max(0, oy); dr1 = sub_m.shape[0] - max(0, -oy)
            dc0 = max(0, ox); dc1 = sub_m.shape[1] - max(0, -ox)
            if r1 > r0 and c1 > c0:
                dil[dr0:dr1, dc0:dc1] += sub_m[r0:r1, c0:c1].astype(np.float32)
    dil = np.clip(dil / 15.0, 0.0, 1.0)
    v_sh_sub = np.linspace(float(sy0) / float(H), float(sy1 - 1) / float(H), sy1 - sy0, dtype=np.float32)[:, None]
    lower_only = np.clip((v_sh_sub - 0.80) / 0.06, 0.0, 1.0)
    sh_a = dil * (~sub_m).astype(np.float32) * lower_only * 0.42
    if np.any(sh_a > 0.01):
        patch = canvas[sy0:sy1, sx0:sx1]
        patch[:] = patch * (1.0 - sh_a[..., None]) + sh_col[None, None, :] * sh_a[..., None]

    local_m = anime_mask[by0:by1, bx0:bx1]
    is_shirt = am["dress_mask"][by0:by1, bx0:bx1]
    is_sleeve = am["sleeve_mask"][by0:by1, bx0:bx1]
    is_neck = am["neck_mask"][by0:by1, bx0:bx1]
    is_head_skin = am["head_skin_mask"][by0:by1, bx0:bx1]
    is_skin = is_head_skin | is_neck
    is_hair = am["hair_mask"][by0:by1, bx0:bx1]
    signed_hair_dist = am["signed_hair_dist"][by0:by1, bx0:bx1]

    yy_l, xx_l = np.mgrid[0:bh, 0:bw].astype(np.float32)
    fx_l = xx_l / max(float(bw), 1.0)
    fy_l = yy_l / max(float(bh), 1.0)
    u_glob = (xx_l + float(bx0)) / max(float(W), 1.0)
    v_glob = (yy_l + float(by0)) / max(float(H), 1.0)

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

    # Round 24..120 + Round 122: Broader, softer warm-ivory sunlit crests (#FAF5E8) against gentle
    # pale-periwinkle shadow folds (#B4C0D4) along Amy's draped reclining linen dress!
    v_lift = 0.0
    dress_cream_hi = np.array([0.980, 0.961, 0.918], dtype=np.float32)  # #FAF5EA Round 130 warmer ivory-cream sunlit upper dress fold
    dress_cream    = np.array([0.966, 0.948, 0.898], dtype=np.float32)  # Round 130 warm sunlit ivory-cream linen body
    dress_peri_hi  = np.array([0.796, 0.824, 0.878], dtype=np.float32)  # soft cool pale-periwinkle transition plane
    dress_peri_shd = np.array([0.678, 0.732, 0.822], dtype=np.float32)  # #B4C0D4-harmonized Round 122 gentle pale-periwinkle shadow fold (B-R=0.144)
    dress_peri_dp  = np.array([0.556, 0.620, 0.742], dtype=np.float32)  # Round 122 clean sculptural periwinkle-lavender deep crease
    dress_peri_r122 = np.array([0.706, 0.753, 0.831], dtype=np.float32) # #B4C0D4 gentle pale-periwinkle soft fold wash (B-R=0.125)

    # Round 88 + Round 99 + Round 114: Warmer sunlit peach-blush face/cheek (#F0C6AC / #E5B498) with soft rose-sienna transition
    skin_sun       = np.array([0.946, 0.808, 0.696], dtype=np.float32)  # Round 114 warm sunlit peach-cream brow/cheek highlight
    skin_cheek     = np.array([0.941, 0.776, 0.675], dtype=np.float32)  # #F0C6AC Round 114 warmer sunlit peach-blush cheek body
    skin_rose_shd  = np.array([0.858, 0.664, 0.562], dtype=np.float32)  # #E5B498-family soft rose-peach cheek & jawline transition
    skin_jaw_cool  = np.array([0.752, 0.576, 0.494], dtype=np.float32)  # soft rose-sienna jaw underside tuck
    skin_blush     = np.array([0.898, 0.706, 0.596], dtype=np.float32)  # #E5B498 Round 114 warm sunlit peach-blush cheek apple

    hair_deep      = np.array([0.088, 0.114, 0.184], dtype=np.float32)  # deep dark navy-charcoal hair core
    hair_mid       = np.array([0.156, 0.200, 0.302], dtype=np.float32)  # swept dark navy-charcoal mid lock
    hair_sheen     = np.array([0.286, 0.356, 0.498], dtype=np.float32)  # Round 103 soft unified cool slate-blue upper crown sheen
    hair_sepia_nav = np.array([0.338, 0.412, 0.548], dtype=np.float32)  # Round 103 unified cool slate-blue crown sheen lift
    hair_rim_umber = np.array([0.418, 0.464, 0.556], dtype=np.float32)  # Round 103 soft cool slate-blue rim sheen strand
    hair_rim_gold  = np.array([0.468, 0.514, 0.602], dtype=np.float32)  # Round 103 soft cool slate-blue crown glint

    char_buf = np.zeros((bh, bw, 3), dtype=np.float32)

    # 2) Round 73: Sculptural Draped Linen Dress with broad cool-periwinkle/lavender-grey gouache shadow folds
    #    sweeping across Amy's torso, waist, and skirt (keeps Round 71 seamless neck/collar & sunlit face intact!)
    if np.any(is_shirt):
        # Soft organic fold field aligned to lifted hip drape, waist tuck, torso ribcage folds, and skirt pleats
        u_dr = np.clip((u_glob - 0.095) / 0.48, 0.0, 1.0)
        v_dr = np.clip((v_glob - (0.69 + v_lift)) / 0.30, 0.0, 1.0)
        drape_wave = (
            0.22 * np.sin(u_dr * 13.0 + v_dr * 6.2 - 0.55)
            + 0.11 * np.cos(u_dr * 23.0 - v_dr * 7.4 + 0.9)
        )
        waist_shd = 0.28 * np.exp(-(((u_glob - 0.375) / 0.088) ** 2 + ((v_glob - (0.815 + v_lift)) / 0.085) ** 2))
        torso_crease = 0.24 * np.exp(-(((u_glob - 0.485) / 0.072) ** 2 + ((v_glob - (0.785 + v_lift)) / 0.056) ** 2))
        skirt_fold_shd = 0.26 * np.exp(-(((u_glob - 0.225) / 0.096) ** 2 + ((v_glob - (0.838 + v_lift)) / 0.068) ** 2))
        under_arm_shd = 0.36 * np.exp(-(((u_glob - 0.465) / 0.098) ** 2 + ((v_glob - (0.882 + v_lift)) / 0.054) ** 2))
        chest_lit = 0.24 * np.exp(-(((u_glob - 0.495) / 0.082) ** 2 + ((v_glob - (0.726 + v_lift)) / 0.044) ** 2))
        arm_lit = 0.26 * np.exp(-(((u_glob - 0.465) / 0.076) ** 2 + ((v_glob - (0.806 + v_lift)) / 0.032) ** 2))
        sv = (
            (1.0 - v_dr) * 0.64
            + 0.14 * (1.0 - u_dr * 0.32)
            + drape_wave + chest_lit + arm_lit
            - waist_shd - torso_crease - skirt_fold_shd - under_arm_shd
        )

        t_lo = np.clip((sv - 0.28) / 0.22, 0.0, 1.0)[..., None]
        t_mid = np.clip((sv - 0.44) / 0.20, 0.0, 1.0)[..., None]
        t_hi = np.clip((sv - 0.64) / 0.18, 0.0, 1.0)[..., None]
        shirt_buf = (
            dress_peri_shd * (1.0 - t_lo)
            + dress_peri_hi * (t_lo * (1.0 - t_mid))
            + dress_cream * (t_mid * (1.0 - t_hi))
            + dress_cream_hi * t_hi
        ).astype(np.float32)

        # Broad flat-brush gouache linen planes (Round 73: sculptural cool-periwinkle/lavender-grey shadow folds
        # across torso, waist, and skirt interleaved with sunlit warm-ivory linen ridges!)
        cloth_strokes = [
            # Sunlit warm-ivory upper contour & fold crests
            (0.09, 0.794 + v_lift, 0.34, 0.746 + v_lift,   4.0, 17.5, dress_cream_hi, 0.92, "flat"),
            (0.24, 0.768 + v_lift, 0.44, 0.740 + v_lift,   3.0, 15.5, dress_cream,    0.86, "flat"),
            (0.39, 0.734 + v_lift, 0.562, 0.696 + v_lift, -4.0, 18.0, dress_cream_hi, 0.94, "flat"),
            (0.45, 0.764 + v_lift, 0.560, 0.732 + v_lift, -3.5, 14.0, dress_cream,    0.84, "flat"),
            # Sculptural cool-periwinkle / lavender-grey shadow folds sweeping across torso, waist, and skirt
            (0.14, 0.822 + v_lift, 0.33, 0.782 + v_lift,   5.0, 15.0, dress_peri_hi,  0.86, "flat"),
            (0.18, 0.846 + v_lift, 0.36, 0.796 + v_lift,   5.5, 14.5, dress_peri_shd, 0.86, "broad"),
            (0.29, 0.826 + v_lift, 0.46, 0.774 + v_lift,   5.0, 14.0, dress_peri_shd, 0.88, "broad"),
            (0.35, 0.854 + v_lift, 0.51, 0.794 + v_lift,   4.8, 13.5, dress_peri_shd, 0.86, "flat"),
            (0.42, 0.812 + v_lift, 0.545, 0.766 + v_lift,  4.0, 12.5, dress_peri_hi,  0.84, "flat"),
            (0.36, 0.812 + v_lift, 0.548, 0.772 + v_lift, -3.2, 12.5, dress_cream_hi, 0.88, "flat"),
            # Lower skirt & under-arm cool-periwinkle shadow valleys
            (0.11, 0.888 + v_lift, 0.38, 0.856 + v_lift,   5.5, 19.0, dress_peri_shd, 0.90, "flat"),
            (0.22, 0.844 + v_lift, 0.42, 0.812 + v_lift,   4.5, 14.5, dress_peri_hi,  0.84, "flat"),
            (0.30, 0.876 + v_lift, 0.47, 0.826 + v_lift,   4.5, 16.0, dress_peri_shd, 0.90, "flat"),
            (0.37, 0.892 + v_lift, 0.552, 0.842 + v_lift,  5.0, 16.5, dress_peri_shd, 0.92, "flat"),
            (0.41, 0.902 + v_lift, 0.558, 0.848 + v_lift,  4.2, 14.0, dress_peri_dp,  0.84, "broad"),
            (0.16, 0.908 + v_lift, 0.39, 0.880 + v_lift,   4.8, 14.5, dress_peri_dp,  0.80, "broad"),
            (0.28, 0.856 + v_lift, 0.44, 0.818 + v_lift,   4.5, 11.5, dress_peri_dp,  0.74, "broad"),
            (0.546, 0.706 + v_lift, 0.570, 0.788 + v_lift, -5.0, 7.5, dress_cream_hi, 0.92, "flat"),
            # Round 105: Extra sculptural warm sunlit cream-ivory top plane vs cool periwinkle-slate fold crease
            (0.18, 0.778 + v_lift, 0.41, 0.738 + v_lift,   3.2, 13.0, dress_cream_hi, 0.88, "flat"),
            (0.26, 0.848 + v_lift, 0.48, 0.804 + v_lift,   4.8, 12.0, dress_peri_dp,  0.76, "broad"),
            # Round 111: Deepened & broadened diagonal cool periwinkle-blue (#98A8C4) fold troughs vs warm cream-ivory (#FAF5E8) ridges
            (0.12, 0.868 + v_lift, 0.34, 0.818 + v_lift,   5.4, 12.0, dress_peri_shd, 0.80, "broad"),
            (0.24, 0.806 + v_lift, 0.46, 0.756 + v_lift,   3.6, 19.0, dress_cream_hi, 0.95, "flat"),
            (0.30, 0.884 + v_lift, 0.49, 0.834 + v_lift,   5.0, 11.0, dress_peri_shd, 0.78, "broad"),
            (0.36, 0.780 + v_lift, 0.548, 0.738 + v_lift, -3.4, 18.5, dress_cream_hi, 0.95, "flat"),
            # Round 130: Warmer ivory-cream (#FAF5EA) sunlit upper dress folds catching summer sun above grass tips
            (0.14, 0.786 + v_lift, 0.38, 0.742 + v_lift,   3.0, 16.5, dress_cream_hi, 0.92, "flat"),
            (0.34, 0.752 + v_lift, 0.538, 0.712 + v_lift, -3.2, 16.0, dress_cream_hi, 0.92, "flat"),
            (0.18, 0.900 + v_lift, 0.40, 0.854 + v_lift,   4.6, 11.0, dress_peri_dp,  0.74, "broad"),
            # Round 120: Sharper broad sunlit warm-ivory crests (#FCF8EE) vs clean cool periwinkle-lavender troughs (#A8B6CE)
            (0.15, 0.790 + v_lift, 0.39, 0.744 + v_lift,   3.0, 16.5, dress_cream_hi,  0.94, "flat"),
            (0.21, 0.858 + v_lift, 0.43, 0.810 + v_lift,   4.8, 12.0, dress_peri_shd,  0.86, "broad"),
            (0.34, 0.772 + v_lift, 0.545, 0.728 + v_lift, -3.2, 16.0, dress_cream_hi,  0.94, "flat"),
            # Round 122: Slightly broader, softer warm-ivory sunlit crests (#FAF5E8) against gentle pale-periwinkle folds (#B4C0D4)
            (0.14, 0.786 + v_lift, 0.42, 0.742 + v_lift,   2.8, 19.5, dress_cream_hi,  0.88, "flat"),
            (0.22, 0.848 + v_lift, 0.46, 0.802 + v_lift,   4.4, 14.0, dress_peri_r122, 0.78, "broad"),
            (0.32, 0.768 + v_lift, 0.548, 0.724 + v_lift, -3.0, 18.0, dress_cream_hi,  0.88, "flat"),
            (0.17, 0.882 + v_lift, 0.41, 0.842 + v_lift,   4.6, 13.5, dress_peri_r122, 0.76, "broad"),
            # Round 132: Subtle, soft diagonal sunlit ivory (#FAF5E6) vs pale slate-blue (#A4B6CE) drapery folds
            (0.16, 0.816 + v_lift, 0.40, 0.764 + v_lift,   3.2, 14.5, np.array([0.980, 0.961, 0.902], dtype=np.float32), 0.76, "flat"),
            (0.20, 0.856 + v_lift, 0.44, 0.804 + v_lift,   4.0, 11.5, np.array([0.643, 0.714, 0.808], dtype=np.float32), 0.68, "broad"),
            (0.31, 0.808 + v_lift, 0.532, 0.752 + v_lift, -2.6, 13.5, np.array([0.980, 0.961, 0.902], dtype=np.float32), 0.76, "flat"),
            (0.34, 0.864 + v_lift, 0.540, 0.810 + v_lift,  4.2, 11.0, np.array([0.643, 0.714, 0.808], dtype=np.float32), 0.66, "broad"),
            # Round 134: Richer broad-brush cool periwinkle-slate fabric folds (#8A9CB8 / #6F83A4) across bodice
            # and skirt hem while preserving the sunlit warm ivory upper ridge (#FAF5EA) for tactile cloth volume
            (0.12, 0.868 + v_lift, 0.34, 0.822 + v_lift,   4.6, 13.0, np.array([0.541, 0.612, 0.722], dtype=np.float32), 0.74, "broad"),
            (0.16, 0.904 + v_lift, 0.39, 0.858 + v_lift,   4.8, 12.0, np.array([0.435, 0.514, 0.643], dtype=np.float32), 0.66, "broad"),
            (0.29, 0.848 + v_lift, 0.48, 0.794 + v_lift,   4.2, 12.5, np.array([0.541, 0.612, 0.722], dtype=np.float32), 0.72, "broad"),
            (0.37, 0.876 + v_lift, 0.544, 0.818 + v_lift,  4.4, 12.0, np.array([0.435, 0.514, 0.643], dtype=np.float32), 0.68, "broad"),
            (0.41, 0.822 + v_lift, 0.548, 0.774 + v_lift,  3.4, 10.5, np.array([0.541, 0.612, 0.722], dtype=np.float32), 0.62, "flat"),
            # Preserve sunlit warm-ivory upper ridge catchlight over the sculpted cool periwinkle-slate bodice/skirt folds
            (0.14, 0.784 + v_lift, 0.39, 0.740 + v_lift,   2.8, 15.0, dress_cream_hi, 0.86, "flat"),
            (0.35, 0.752 + v_lift, 0.546, 0.710 + v_lift, -3.0, 14.5, dress_cream_hi, 0.88, "flat"),
            # Round 138: Sharpened sculptural warm-ivory sunlit dress plane (#FCF8EC) vs cool lavender-slate fold troughs (#8597B6 / #6C7FA2)
            (0.15, 0.864 + v_lift, 0.36, 0.816 + v_lift,   4.2, 11.0, np.array([0.522, 0.592, 0.714], dtype=np.float32), 0.72, "broad"),
            (0.31, 0.856 + v_lift, 0.51, 0.802 + v_lift,   4.0, 11.0, np.array([0.424, 0.498, 0.635], dtype=np.float32), 0.66, "broad"),
            (0.16, 0.782 + v_lift, 0.41, 0.738 + v_lift,   2.6, 14.0, np.array([0.988, 0.973, 0.925], dtype=np.float32), 0.88, "flat"),
            (0.36, 0.748 + v_lift, 0.548, 0.708 + v_lift, -2.8, 13.5, np.array([0.988, 0.973, 0.925], dtype=np.float32), 0.90, "flat"),
            # Round 142: Sharper angular sunlit warm-cream (#F9F6EA) vs cool-lavender-slate (#8F9FB8 / #7385A6) linen dress facets
            (0.14, 0.872 + v_lift, 0.35, 0.822 + v_lift,   2.2, 10.5, np.array([0.561, 0.624, 0.722], dtype=np.float32), 0.76, "flat"),
            (0.29, 0.862 + v_lift, 0.49, 0.806 + v_lift,   2.0, 10.0, np.array([0.451, 0.522, 0.651], dtype=np.float32), 0.72, "flat"),
            (0.38, 0.884 + v_lift, 0.542, 0.830 + v_lift,  2.2,  9.5, np.array([0.561, 0.624, 0.722], dtype=np.float32), 0.70, "flat"),
            (0.15, 0.788 + v_lift, 0.40, 0.742 + v_lift,   1.8, 13.5, np.array([0.976, 0.965, 0.918], dtype=np.float32), 0.90, "flat"),
            (0.35, 0.754 + v_lift, 0.546, 0.712 + v_lift, -1.8, 13.0, np.array([0.976, 0.965, 0.918], dtype=np.float32), 0.92, "flat"),
            # Round 144: Clean broad-brush cream-white sunlit upper folds (#F4F0E5) vs cool periwinkle shadow folds (#C2C9D6)
            (0.15, 0.782 + v_lift, 0.42, 0.738 + v_lift,   2.0, 15.0, np.array([0.957, 0.941, 0.898], dtype=np.float32), 0.86, "flat"),
            (0.34, 0.750 + v_lift, 0.546, 0.710 + v_lift, -2.0, 14.5, np.array([0.957, 0.941, 0.898], dtype=np.float32), 0.88, "flat"),
            (0.18, 0.858 + v_lift, 0.41, 0.808 + v_lift,   2.4, 11.5, np.array([0.761, 0.788, 0.839], dtype=np.float32), 0.64, "broad"),
            (0.33, 0.854 + v_lift, 0.530, 0.800 + v_lift,  2.2, 11.0, np.array([0.761, 0.788, 0.839], dtype=np.float32), 0.62, "broad"),
            # Round 146: Deepened cool-lavender/sky-blue shadow fold accents (#7C90B2 / #94A6C4) across Amy's
            # white dress torso/skirt against warm sunlit cream highlights (#FAF6EA)
            (0.14, 0.870 + v_lift, 0.37, 0.818 + v_lift,   3.0, 12.0, np.array([0.486, 0.565, 0.698], dtype=np.float32), 0.72, "broad"),
            (0.30, 0.862 + v_lift, 0.522, 0.804 + v_lift,  2.8, 11.5, np.array([0.580, 0.651, 0.769], dtype=np.float32), 0.70, "broad"),
            (0.16, 0.778 + v_lift, 0.41, 0.734 + v_lift,   1.8, 14.5, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.90, "flat"),
            (0.35, 0.746 + v_lift, 0.548, 0.706 + v_lift, -1.8, 14.0, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.92, "flat"),
            # Round 148: Subtle cool periwinkle-lavender shadow creases (#768AB0 / #8FA2C2) & warm cream sunlit highlights (#FBF7EC)
            (0.17, 0.864 + v_lift, 0.39, 0.812 + v_lift,   2.6, 11.0, np.array([0.463, 0.541, 0.690], dtype=np.float32), 0.68, "broad"),
            (0.32, 0.858 + v_lift, 0.518, 0.802 + v_lift,  2.4, 10.5, np.array([0.561, 0.635, 0.761], dtype=np.float32), 0.66, "broad"),
            (0.18, 0.772 + v_lift, 0.43, 0.730 + v_lift,   1.6, 14.0, np.array([0.984, 0.969, 0.925], dtype=np.float32), 0.90, "flat"),
            (0.36, 0.742 + v_lift, 0.546, 0.704 + v_lift, -1.6, 13.5, np.array([0.984, 0.969, 0.925], dtype=np.float32), 0.92, "flat"),
            # Round 150: Bold angled broad-brush cool-periwinkle/lavender-grey dress fold facets (#6C82AA / #8498BC)
            # contrasted against crisp sunlit warm-ivory ridges (#FCF9EE) across Amy's torso and skirt
            (0.13, 0.876 + v_lift, 0.34, 0.822 + v_lift,   1.8, 12.2, np.array([0.424, 0.510, 0.667], dtype=np.float32), 0.74, "flat"),
            (0.27, 0.866 + v_lift, 0.48, 0.806 + v_lift,   1.6, 11.8, np.array([0.518, 0.596, 0.737], dtype=np.float32), 0.72, "flat"),
            (0.39, 0.872 + v_lift, 0.544, 0.816 + v_lift,  1.8, 11.0, np.array([0.424, 0.510, 0.667], dtype=np.float32), 0.70, "flat"),
            (0.15, 0.776 + v_lift, 0.42, 0.730 + v_lift,   1.4, 15.0, np.array([0.988, 0.976, 0.933], dtype=np.float32), 0.92, "flat"),
            (0.34, 0.744 + v_lift, 0.548, 0.702 + v_lift, -1.4, 14.5, np.array([0.988, 0.976, 0.933], dtype=np.float32), 0.94, "flat"),
            # Round 152: Broader, flatter gouache dress pleats with cool periwinkle/slate-blue shadow bands
            # (#96ACC8–#B5C6DC) tucked along waist & skirt creases against warm sunlit cream highlights (#F4F2E8)
            (0.11, 0.884 + v_lift, 0.36, 0.830 + v_lift,   1.4, 14.2, np.array([0.588, 0.675, 0.784], dtype=np.float32), 0.72, "flat"),
            (0.24, 0.872 + v_lift, 0.49, 0.812 + v_lift,   1.2, 13.8, np.array([0.710, 0.776, 0.863], dtype=np.float32), 0.70, "flat"),
            (0.37, 0.866 + v_lift, 0.546, 0.810 + v_lift,  1.4, 12.8, np.array([0.588, 0.675, 0.784], dtype=np.float32), 0.68, "flat"),
            (0.14, 0.786 + v_lift, 0.44, 0.736 + v_lift,   1.2, 16.4, np.array([0.957, 0.949, 0.910], dtype=np.float32), 0.90, "flat"),
            (0.32, 0.752 + v_lift, 0.550, 0.708 + v_lift, -1.2, 15.6, np.array([0.957, 0.949, 0.910], dtype=np.float32), 0.92, "flat"),
            # Round 154: Richer sculpted gouache dress folds — cool periwinkle-lavender shadow troughs (#6E82B0 / #869BC6)
            # alternating with warm cream sunlit ridge strokes (#F9F4E6 / #F4EDD9) sculpting Amy's waist & skirt folds
            (0.14, 0.878 + v_lift, 0.35, 0.824 + v_lift,   2.0,  9.8, np.array([0.431, 0.510, 0.690], dtype=np.float32), 0.60, "flat"),
            (0.28, 0.868 + v_lift, 0.48, 0.812 + v_lift,   1.8,  9.4, np.array([0.525, 0.608, 0.776], dtype=np.float32), 0.58, "broad"),
            (0.41, 0.864 + v_lift, 0.542, 0.808 + v_lift,  2.0,  9.0, np.array([0.431, 0.510, 0.690], dtype=np.float32), 0.56, "flat"),
            (0.16, 0.808 + v_lift, 0.40, 0.758 + v_lift,   1.6, 13.8, np.array([0.976, 0.957, 0.902], dtype=np.float32), 0.90, "flat"),
            (0.29, 0.778 + v_lift, 0.51, 0.732 + v_lift,   1.4, 13.4, np.array([0.957, 0.929, 0.851], dtype=np.float32), 0.88, "flat"),
            (0.39, 0.746 + v_lift, 0.548, 0.704 + v_lift, -1.5, 14.0, np.array([0.976, 0.957, 0.902], dtype=np.float32), 0.92, "flat"),
            # Round 156: Deepened broad angled gouache fold planes on Amy's white linen dress — warm cream-ivory sunlit
            # ridges (#FAF6E8 / #F5EEDB) contrasted with cool dusty slate-blue shadow troughs (#687EA8 / #7E93BA)
            (0.12, 0.892 + v_lift, 0.30, 0.844 + v_lift,   1.8,  8.8, np.array([0.408, 0.494, 0.659], dtype=np.float32), 0.56, "flat"),
            (0.18, 0.884 + v_lift, 0.36, 0.838 + v_lift,   1.6,  8.4, np.array([0.494, 0.576, 0.729], dtype=np.float32), 0.52, "broad"),
            (0.42, 0.902 + v_lift, 0.538, 0.864 + v_lift,  1.6,  7.4, np.array([0.494, 0.576, 0.729], dtype=np.float32), 0.42, "flat"),
            (0.15, 0.822 + v_lift, 0.43, 0.772 + v_lift,   1.4, 18.8, np.array([0.980, 0.965, 0.910], dtype=np.float32), 0.96, "flat"),
            (0.26, 0.808 + v_lift, 0.53, 0.758 + v_lift,   1.2, 19.5, np.array([0.980, 0.965, 0.910], dtype=np.float32), 0.96, "flat"),
            (0.36, 0.754 + v_lift, 0.548, 0.708 + v_lift, -1.4, 18.5, np.array([0.980, 0.965, 0.910], dtype=np.float32), 0.96, "flat"),
            # Round 158: Soften the large cool periwinkle-blue shadow patch at the bottom of Amy's white dress toward
            # warmer pearl-grey (#A5A29B / #95948F) and ivory-cream (#EFEAE0 / #FAF6EA) linen fold shading
            (0.11, 0.888 + v_lift, 0.35, 0.838 + v_lift,   1.5, 13.8, np.array([0.645, 0.635, 0.608], dtype=np.float32), 0.70, "flat"),
            (0.21, 0.878 + v_lift, 0.45, 0.824 + v_lift,   1.4, 13.2, np.array([0.585, 0.580, 0.562], dtype=np.float32), 0.66, "broad"),
            (0.35, 0.880 + v_lift, 0.542, 0.834 + v_lift,  1.5, 11.8, np.array([0.645, 0.635, 0.608], dtype=np.float32), 0.66, "flat"),
            (0.14, 0.810 + v_lift, 0.41, 0.764 + v_lift,   1.3, 14.4, np.array([0.937, 0.918, 0.878], dtype=np.float32), 0.78, "flat"),
            (0.26, 0.790 + v_lift, 0.52, 0.744 + v_lift,   1.2, 14.2, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.84, "flat"),
            # Round 160: Keep Amy's white linen dress bright and clean across the upper-mid torso (#FCF9F0 / #F5F2EA)
            # with gentle cool pearl-grey folds (#A8B4C6 / #C8D0DC, no dark heavy clumps) so clean linen & fold depth both read crisply
            (0.22, 0.868 + v_lift, 0.47, 0.822 + v_lift,   1.4, 13.0, np.array([0.659, 0.706, 0.776], dtype=np.float32), 0.52, "flat"),
            (0.34, 0.874 + v_lift, 0.540, 0.830 + v_lift,  1.4, 11.8, np.array([0.784, 0.816, 0.863], dtype=np.float32), 0.46, "broad"),
            (0.24, 0.808 + v_lift, 0.50, 0.762 + v_lift,   1.2, 16.0, np.array([0.961, 0.949, 0.918], dtype=np.float32), 0.88, "flat"),
            (0.27, 0.776 + v_lift, 0.544, 0.732 + v_lift,  1.0, 18.0, np.array([0.988, 0.976, 0.941], dtype=np.float32), 0.94, "flat"),
            (0.30, 0.818 + v_lift, 0.532, 0.776 + v_lift,  1.2, 13.0, np.array([0.949, 0.941, 0.914], dtype=np.float32), 0.76, "flat"),
            # Round 162: Gently soften slightly saturated blue-periwinkle shadow cast on Amy's lower-left white dress
            # toward warmer pearl-cream (#FBF7EC / #F3EEE4) & pale dove-lavender (#B8B6C0 / #A7A6B4) broad-brush linen folds
            (0.10, 0.888 + v_lift, 0.36, 0.840 + v_lift,   1.4, 15.0, np.array([0.722, 0.714, 0.753], dtype=np.float32), 0.54, "flat"),
            (0.17, 0.878 + v_lift, 0.44, 0.830 + v_lift,   1.3, 14.2, np.array([0.655, 0.651, 0.706], dtype=np.float32), 0.48, "broad"),
            (0.13, 0.842 + v_lift, 0.40, 0.794 + v_lift,   1.2, 16.5, np.array([0.953, 0.933, 0.894], dtype=np.float32), 0.72, "flat"),
            (0.20, 0.814 + v_lift, 0.48, 0.768 + v_lift,   1.1, 16.0, np.array([0.984, 0.969, 0.925], dtype=np.float32), 0.84, "flat"),
            (0.30, 0.872 + v_lift, 0.525, 0.830 + v_lift,  1.3, 12.2, np.array([0.722, 0.714, 0.753], dtype=np.float32), 0.42, "broad"),
            # Round 164: Continuous creamy-ivory linen folds (#FAF4E6 / #F6EEDD) with gentle diagonal
            # cool pearl-lavender crease ribs (#B8B4C6 / #AAA6BA) sweeping across the full dress body
            (0.11, 0.882 + v_lift, 0.40, 0.832 + v_lift,   1.3, 14.5, np.array([0.722, 0.706, 0.776], dtype=np.float32), 0.48, "flat"),
            (0.16, 0.848 + v_lift, 0.47, 0.798 + v_lift,   1.2, 15.0, np.array([0.855, 0.831, 0.788], dtype=np.float32), 0.44, "flat"),
            (0.22, 0.806 + v_lift, 0.532, 0.758 + v_lift,  1.1, 16.8, np.array([0.980, 0.957, 0.898], dtype=np.float32), 0.78, "flat"),
            (0.14, 0.786 + v_lift, 0.45, 0.742 + v_lift,   1.0, 16.2, np.array([0.973, 0.949, 0.886], dtype=np.float32), 0.76, "flat"),
            (0.28, 0.768 + v_lift, 0.546, 0.724 + v_lift, -1.0, 15.6, np.array([0.980, 0.957, 0.898], dtype=np.float32), 0.78, "flat"),
            (0.18, 0.864 + v_lift, 0.43, 0.816 + v_lift,   1.5, 11.4, np.array([0.698, 0.682, 0.753], dtype=np.float32), 0.48, "broad"),
            (0.29, 0.854 + v_lift, 0.526, 0.808 + v_lift,  1.4, 10.8, np.array([0.667, 0.651, 0.729], dtype=np.float32), 0.46, "broad"),
            (0.36, 0.812 + v_lift, 0.542, 0.770 + v_lift,  1.3, 10.2, np.array([0.745, 0.729, 0.796], dtype=np.float32), 0.30, "broad"),
            # Round 166: Subtle sculptural pale-lavender (#C0BCD0 / #B2AEC2) and warm-ivory (#FBF5E8 / #F5EEDB)
            # linen drape creases along Amy's skirt (preserving clean linen >= 0.46!)
            (0.13, 0.868 + v_lift, 0.41, 0.820 + v_lift,   1.4, 12.6, np.array([0.753, 0.737, 0.816], dtype=np.float32), 0.40, "broad"),
            (0.23, 0.846 + v_lift, 0.49, 0.798 + v_lift,   1.3, 11.8, np.array([0.698, 0.682, 0.761], dtype=np.float32), 0.38, "broad"),
            (0.33, 0.834 + v_lift, 0.538, 0.788 + v_lift,  1.2, 10.8, np.array([0.753, 0.737, 0.816], dtype=np.float32), 0.32, "broad"),
            (0.15, 0.822 + v_lift, 0.44, 0.774 + v_lift,   1.1, 15.8, np.array([0.984, 0.961, 0.910], dtype=np.float32), 0.74, "flat"),
            (0.24, 0.792 + v_lift, 0.525, 0.746 + v_lift,  1.0, 15.4, np.array([0.961, 0.933, 0.859], dtype=np.float32), 0.70, "flat"),
            (0.31, 0.762 + v_lift, 0.548, 0.718 + v_lift, -0.9, 14.8, np.array([0.984, 0.961, 0.910], dtype=np.float32), 0.72, "flat"),
            # Round 172: Broader alternating sunlit creamy-ivory (#FCF8EC) and soft cool-periwinkle (#BFC7DC)
            # gouache linen fold planes across Amy's white dress (preserving luma_hi - luma_lo >= 0.08 & clean_linen >= 0.46!)
            (0.14, 0.888 + v_lift, 0.46, 0.846 + v_lift,   1.3, 15.8, np.array([0.588, 0.620, 0.733], dtype=np.float32), 0.42, "broad"),
            (0.24, 0.880 + v_lift, 0.520, 0.838 + v_lift,  1.2, 15.2, np.array([0.604, 0.635, 0.745], dtype=np.float32), 0.40, "broad"),
            (0.22, 0.838 + v_lift, 0.510, 0.796 + v_lift,  1.1, 13.8, np.array([0.749, 0.780, 0.863], dtype=np.float32), 0.30, "broad"),
            (0.18, 0.786 + v_lift, 0.47, 0.742 + v_lift,   1.0, 17.6, np.array([0.988, 0.973, 0.925], dtype=np.float32), 0.82, "flat"),
            (0.26, 0.768 + v_lift, 0.534, 0.724 + v_lift,  0.9, 17.2, np.array([0.988, 0.973, 0.925], dtype=np.float32), 0.84, "flat"),
            (0.31, 0.752 + v_lift, 0.548, 0.710 + v_lift, -0.8, 16.4, np.array([0.988, 0.973, 0.925], dtype=np.float32), 0.82, "flat"),
            # Round 180: 5 soft cool periwinkle-lavender (#9EAECC, hue 219.1 deg) gouache drape shadow feathers
            # contrasting warm ivory (#FAF6EA) sunlit folds along the lower-left dress waist/hem fold trough
            # (x in [0.22, 0.42], y in [0.74, 0.88], strictly inside is_shirt -> zero face/hair overlap,
            # clean_linen >= 0.46, and exact 0.0 hold stillness!)
            (0.22, 0.862 + v_lift, 0.37, 0.828 + v_lift,   1.2, 13.4, np.array([0.620, 0.682, 0.800], dtype=np.float32), 0.30, "broad"),
            (0.26, 0.848 + v_lift, 0.41, 0.812 + v_lift,   1.1, 12.8, np.array([0.620, 0.682, 0.800], dtype=np.float32), 0.28, "broad"),
            (0.24, 0.874 + v_lift, 0.39, 0.842 + v_lift,   1.2, 12.6, np.array([0.620, 0.682, 0.800], dtype=np.float32), 0.26, "broad"),
            (0.23, 0.794 + v_lift, 0.41, 0.752 + v_lift,   1.0, 16.2, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.80, "flat"),
            (0.25, 0.818 + v_lift, 0.42, 0.776 + v_lift,   1.0, 15.8, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.78, "flat"),
            # Round 184: 5 subtle warm cream-ivory (#FAF6EA) sunlit upper-crest strokes contrasting soft cool
            # periwinkle (#A4B2CC, hue 219.0 deg, 0% cyan_teal) shadow crevices strictly inside Amy's white
            # dress lower-mid skirt fold (x in [0.18, 0.44], y in [0.70, 0.86], strictly inside is_shirt!)
            (0.19, 0.848 + v_lift, 0.36, 0.816 + v_lift,   1.1, 12.4, np.array([0.643, 0.698, 0.800], dtype=np.float32), 0.26, "broad"),
            (0.24, 0.834 + v_lift, 0.43, 0.800 + v_lift,   1.1, 12.2, np.array([0.643, 0.698, 0.800], dtype=np.float32), 0.25, "broad"),
            (0.18, 0.776 + v_lift, 0.36, 0.736 + v_lift,   0.9, 15.4, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.80, "flat"),
            (0.22, 0.756 + v_lift, 0.41, 0.716 + v_lift,   0.9, 15.6, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.82, "flat"),
            (0.26, 0.788 + v_lift, 0.44, 0.746 + v_lift,   0.9, 15.0, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.78, "flat"),
            # Round 188: 5 sculptural cool periwinkle-lavender (#98AAC6, hue 216.5 deg > 203.0 deg, 0% cyan_teal)
            # fold shadow strokes alternating with warm sunlit ivory (#FAF6EA) ridge highlights along Amy's
            # mid-skirt (x in [0.16, 0.44], y in [0.72, 0.88], strictly inside is_shirt -> clean_linen >= 0.46,
            # 0 green specks, and exact 0.0 hold stillness!)
            (0.17, 0.864 + v_lift, 0.35, 0.830 + v_lift,   1.1, 12.2, np.array([0.596, 0.667, 0.776], dtype=np.float32), 0.25, "broad"),
            (0.23, 0.846 + v_lift, 0.42, 0.812 + v_lift,   1.1, 12.0, np.array([0.596, 0.667, 0.776], dtype=np.float32), 0.24, "broad"),
            (0.16, 0.794 + v_lift, 0.34, 0.754 + v_lift,   0.9, 15.2, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.80, "flat"),
            (0.21, 0.772 + v_lift, 0.40, 0.732 + v_lift,   0.9, 15.4, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.82, "flat"),
            (0.26, 0.804 + v_lift, 0.44, 0.764 + v_lift,   0.9, 14.8, np.array([0.980, 0.965, 0.918], dtype=np.float32), 0.78, "flat"),
        ]
        for ci, (u0_c, v0_c, u1_c, v1_c, sag_f, hw_f, col_f, alp_f, bkind) in enumerate(cloth_strokes):
            b_arr, v_arr = (br_b, br_v) if bkind == "broad" else (flat_b, flat_v)
            bi = ci % len(b_arr)
            draw_curved_stroke(
                shirt_buf,
                u0_c * W - bx0, v0_c * H - by0, u1_c * W - bx0, v1_c * H - by0,
                sag_f * s, hw_f * s, b_arr[bi], col_f, None, alp_f,
                val_mod_tex=(v_arr[bi] if v_arr is not None else None), val_strength=0.064,
            )

        # Round 162: Gentle warm pearl-dove glaze strictly on lower-left dress pixels with excess blue-periwinkle cast
        c_r162_dove_glaze = np.array([0.718, 0.706, 0.737], dtype=np.float32)  # #B7B4BC warm pearl-dove linen softener (preserves luma_hi - luma_lo >= 0.08)
        ll_blue_ex_162 = np.clip((shirt_buf[..., 2] - shirt_buf[..., 0] - np.float32(0.055)) / np.float32(0.14), 0.0, 1.0)
        ll_dress_env_162 = (
            np.clip((np.float32(0.48) - u_glob) / np.float32(0.14), 0.0, 1.0)
            * np.clip((v_glob - np.float32(0.78 + v_lift)) / np.float32(0.06), 0.0, 1.0)
        )
        w_r162_soft = (ll_blue_ex_162 * ll_dress_env_162 * np.float32(0.44))[..., None]
        shirt_buf = shirt_buf * (1.0 - w_r162_soft) + c_r162_dove_glaze[None, None, :] * w_r162_soft

        # Round 164: Soften stark bright-white upper-mid torso band into warm creamy-ivory linen (#FAF4E6)
        # and unify any remaining localized cool-blue lower smudge into soft pearl-lavender (#B4B0C2)
        c_r164_creamy_ivory = np.array([0.976, 0.953, 0.894], dtype=np.float32)  # #F9F3E4 continuous creamy-ivory linen
        c_r164_pearl_lav    = np.array([0.706, 0.690, 0.761], dtype=np.float32)  # #B4B0C2 gentle pearl-lavender crease veil
        sh_luma_164 = (0.2126 * shirt_buf[..., 0] + 0.7152 * shirt_buf[..., 1] + 0.0722 * shirt_buf[..., 2]).astype(np.float32)
        stark_hi_164 = np.clip((sh_luma_164 - np.float32(0.915)) / np.float32(0.075), 0.0, 1.0)
        w_r164_ivory = (stark_hi_164 * np.float32(0.34))[..., None]
        shirt_buf = shirt_buf * (1.0 - w_r164_ivory) + c_r164_creamy_ivory[None, None, :] * w_r164_ivory
        smudge_blue_164 = np.clip((shirt_buf[..., 2] - shirt_buf[..., 0] - np.float32(0.050)) / np.float32(0.12), 0.0, 1.0)
        smudge_env_164 = np.clip((v_glob - np.float32(0.78 + v_lift)) / np.float32(0.06), 0.0, 1.0)
        w_r164_lav = (smudge_blue_164 * smudge_env_164 * np.float32(0.36))[..., None]
        shirt_buf = shirt_buf * (1.0 - w_r164_lav) + c_r164_pearl_lav[None, None, :] * w_r164_lav

        # Warm sunlit cream rim (#FAF7EE) along upper dress contour + subtle olive meadow bounce along grass-nestled hem
        rim_shirt = is_shirt & (dist_in <= 6.2 * s) & (v_glob < 0.80)
        if np.any(rim_shirt):
            rk_s = np.clip((6.2 * s - dist_in[rim_shirt]) / (6.2 * s), 0.0, 1.0) ** 1.25 * 0.76
            shirt_buf[rim_shirt] = shirt_buf[rim_shirt] * (1.0 - rk_s[:, None]) + dress_cream_hi[None, :] * rk_s[:, None]

        g_bounce = np.array([0.685, 0.752, 0.375], dtype=np.float32)
        bounce_k = np.clip((v_glob - 0.88) / 0.11, 0.0, 1.0) ** 1.25 * 0.28
        shirt_buf = shirt_buf * (1.0 - bounce_k[..., None]) + g_bounce[None, None, :] * bounce_k[..., None]
        char_buf[is_shirt] = np.clip(shirt_buf[is_shirt], 0.04, 0.958)

    # 3) Round 54: Softened Cheek-to-Neck-to-Collar Transition & Enlarged Serene Upturned Oval Head
    #    (warmer sunlit upper-left cheek highlight -> smooth curved rose-peach jawline/throat shadow ->
    #     softly feathered scoop-collar linen edge; 100% unobstructed sunlit cheek!)
    if np.any(is_skin):
        su_sk = np.clip((u_glob - 0.555) / 0.165, 0.0, 1.0)
        sv_sk = np.clip((v_glob - (0.640 + v_lift)) / 0.195, 0.0, 1.0)
        sk_lit = np.clip(0.88 - 0.22 * su_sk - 0.42 * sv_sk, 0.0, 1.0)
        # Round 88 + Round 99 + Round 107 + Round 114: Warmer sunlit peach-blush cheek (#F0C6AC/#E5B498) -> subtle warm-umber chin/neck shadow nestling into dark hair!
        skin_sun_warm = np.array([0.946, 0.804, 0.694], dtype=np.float32)
        skin_neck_rose = np.array([0.822, 0.622, 0.514], dtype=np.float32)   # soft rose-sienna neck/jawline transition
        skin_throat_shd = np.array([0.718, 0.526, 0.422], dtype=np.float32)  # #B7866B Round 107 subtle warm-umber chin/neck shadow nestling into hair
        t_nk_u = np.clip((u_glob - 0.558) / 0.068, 0.0, 1.0)
        t_nk_v = np.clip((v_glob - (0.768 + v_lift)) / 0.064, 0.0, 1.0)
        jaw_curve_shd = np.exp(-(((u_glob - 0.608) / 0.036) ** 2 + ((v_glob - (0.802 + v_lift)) / 0.032) ** 2))
        chin_hair_nest = np.exp(-(((u_glob - 0.658) / 0.044) ** 2 + ((v_glob - (0.812 + v_lift)) / 0.026) ** 2))
        neck_shd_w = np.clip(
            (0.70 + 0.22 * t_nk_v + 0.08 * (1.0 - t_nk_u)) * is_neck.astype(np.float32)
            + 0.34 * jaw_curve_shd
            + 0.24 * chin_hair_nest * is_head_skin.astype(np.float32),
            0.0, 0.92,
        )
        t_hi_s = np.clip((sk_lit - 0.45) / 0.34, 0.0, 1.0)[..., None]
        t_sh_s = np.clip((0.44 - sk_lit) / 0.34, 0.0, 1.0)[..., None]
        skin_buf = skin_cheek[None, None, :] * (1.0 - t_hi_s) + skin_sun_warm[None, None, :] * t_hi_s
        skin_buf = skin_buf * (1.0 - 0.50 * t_sh_s) + skin_rose_shd[None, None, :] * (0.50 * t_sh_s)
        throat_t = np.clip(0.32 * t_nk_v + 0.46 * jaw_curve_shd, 0.0, 1.0)[..., None]
        neck_col_grad = skin_neck_rose[None, None, :] * (1.0 - throat_t) + skin_throat_shd[None, None, :] * throat_t
        skin_buf = skin_buf * (1.0 - neck_shd_w[..., None]) + neck_col_grad * neck_shd_w[..., None]

        # Round 99 + Round 114: Warm sunlit peach-blush cheek transition (#E5B498) right on the sunlit apple & lower cheek contour
        blush_w = (0.40 * np.exp(-(((u_glob - 0.648) / 0.038) ** 2 + ((v_glob - (0.746 + v_lift)) / 0.036) ** 2)))[..., None].astype(np.float32)
        skin_buf = skin_buf * (1.0 - blush_w) + skin_blush[None, None, :] * blush_w

        # Broad flat-brush gouache skin planes on enlarged upturned oval brow, cheek & soft curved jaw shadow tuck
        for si, (u0_k, v0_k, u1_k, v1_k, sag_k, hw_k, col_k, alp_k) in enumerate([
            (0.606, 0.694 + v_lift, 0.692, 0.680 + v_lift, -2.5, 13.5, skin_sun_warm,  0.76),
            (0.604, 0.734 + v_lift, 0.690, 0.724 + v_lift, -2.0, 14.5, skin_cheek,     0.80),
            (0.612, 0.774 + v_lift, 0.692, 0.764 + v_lift,  2.0, 11.5, skin_cheek,     0.66),
            (0.588, 0.786 + v_lift, 0.616, 0.772 + v_lift,  2.6,  6.2, skin_neck_rose, 0.44),
            (0.626, 0.806 + v_lift, 0.690, 0.788 + v_lift,  4.2,  8.5, skin_rose_shd,  0.30),
        ]):
            bi = (si + 2) % len(flat_b)
            draw_curved_stroke(
                skin_buf,
                u0_k * W - bx0, v0_k * H - by0, u1_k * W - bx0, v1_k * H - by0,
                sag_k * s, hw_k * s, flat_b[bi], col_k, None, alp_k,
                val_mod_tex=(flat_v[bi] if flat_v is not None else None), val_strength=0.038,
            )

        # Soft hairline cast shadow on forehead/temple right along the curved bangs
        bang_shd_m = is_head_skin & (signed_hair_dist > -12.0 * s)
        if np.any(bang_shd_m):
            bk = np.clip((signed_hair_dist[bang_shd_m] + 12.0 * s) / (12.0 * s), 0.0, 1.0) ** 1.5 * 0.34
            skin_buf[bang_shd_m] = skin_buf[bang_shd_m] * (1.0 - bk[:, None]) + skin_jaw_cool[None, :] * bk[:, None]

        # Serene closed minimalist anime eyelash arc & delicate brow following the lifted ~24 deg upturned oval face
        lash_col = np.array([0.485, 0.388, 0.365], dtype=np.float32)
        draw_curved_stroke(
            skin_buf,
            0.654 * W - bx0, (0.718 + v_lift) * H - by0, 0.680 * W - bx0, (0.708 + v_lift) * H - by0,
            2.2 * s, 1.55 * s, sw_b[0], lash_col, None, 0.68, capillary_rim=0.0,
        )
        draw_curved_stroke(
            skin_buf,
            0.668 * W - bx0, (0.695 + v_lift) * H - by0, 0.692 * W - bx0, (0.688 + v_lift) * H - by0,
            -1.3 * s, 1.15 * s, sw_b[1], lash_col, None, 0.44, capillary_rim=0.0,
        )

        # Warm sunlit peach-ivory rim highlight along upper-left profile (brow/cheek/chin — zero yellow-cream wash!)
        skin_rim_peach = np.array([0.954, 0.848, 0.748], dtype=np.float32)
        rim_skin = is_head_skin & (dist_in <= 5.2 * s) & (v_glob < (0.76 + v_lift)) & (u_glob < 0.70)
        if np.any(rim_skin):
            rk_k = np.clip((5.2 * s - dist_in[rim_skin]) / (5.2 * s), 0.0, 1.0) ** 1.35 * 0.48
            skin_buf[rim_skin] = skin_buf[rim_skin] * (1.0 - rk_k[:, None]) + skin_rim_peach[None, :] * rk_k[:, None]

        # Soft warm-ivory linen scoop-collar shadow feather strictly along the narrow curved collar overlap
        # (u <= 0.592 inside is_neck; warm neutral ivory linen R-B <= 0.14, ZERO cool blue-grey bar or green gap!)
        collar_warm_linen = np.array([0.896, 0.888, 0.870], dtype=np.float32)
        collar_lip_w = (
            np.clip((0.598 - u_glob) / 0.010, 0.0, 1.0)
            * is_neck.astype(np.float32)
            * 0.96
        )[..., None]
        skin_buf = skin_buf * (1.0 - collar_lip_w) + collar_warm_linen[None, None, :] * collar_lip_w

        char_buf[is_skin] = np.clip(skin_buf[is_skin], 0.04, 0.958)

        # Round 54 + 65: Softly feather the curved white-linen scoop-collar mound into the jawline shadow tuck
        # (normalized 3-pass AA strictly at the internal dress-to-neck seam -> zero meadow bleed, zero straight bar!)
        if np.any(is_shirt) and np.any(is_neck):
            sh_aa = is_shirt.astype(np.float32)
            nk_aa = is_neck.astype(np.float32)
            for _ in range(3):
                p_sh = np.pad(sh_aa, 1, mode="edge")
                sh_aa = (
                    p_sh[:-2, :-2] + 2.0 * p_sh[:-2, 1:-1] + p_sh[:-2, 2:]
                    + 2.0 * p_sh[1:-1, :-2] + 4.0 * p_sh[1:-1, 1:-1] + 2.0 * p_sh[1:-1, 2:]
                    + p_sh[2:, :-2] + 2.0 * p_sh[2:, 1:-1] + p_sh[2:, 2:]
                ) / 16.0
                p_nk = np.pad(nk_aa, 1, mode="edge")
                nk_aa = (
                    p_nk[:-2, :-2] + 2.0 * p_nk[:-2, 1:-1] + p_nk[:-2, 2:]
                    + 2.0 * p_nk[1:-1, :-2] + 4.0 * p_nk[1:-1, 1:-1] + 2.0 * p_nk[1:-1, 2:]
                    + p_nk[2:, :-2] + 2.0 * p_nk[2:, 1:-1] + p_nk[2:, 2:]
                ) / 16.0
            collar_seam = (is_shirt | is_neck) & (sh_aa > 0.03) & (nk_aa > 0.03)
            if np.any(collar_seam):
                t_col = (sh_aa[collar_seam] / np.maximum(sh_aa[collar_seam] + nk_aa[collar_seam], 1e-4))[:, None]
                # Gentle warm cream-peach seam bridge between linen scoop collar & neck
                char_buf[collar_seam] = np.clip(
                    skin_buf[collar_seam] * (1.0 - t_col) + shirt_buf[collar_seam] * t_col,
                    0.04, 0.958,
                )

    # 4) Flowing Dark-Indigo Hair curving around the crown & spilling softly into the meadow grass
    if np.any(is_hair):
        hy_k, hx_k = np.where(is_hair)
        hr_x0, hr_x1 = float(hx_k.min()), float(hx_k.max())
        hr_y0, hr_y1 = float(hy_k.min()), float(hy_k.max())
        hr_w = max(hr_x1 - hr_x0, 8.0 * s)
        hr_h = max(hr_y1 - hr_y0, 8.0 * s)
        hu = (xx_l - hr_x0) / hr_w
        hv = (yy_l - hr_y0) / hr_h

        h_lit_k = np.clip(0.76 - 0.52 * hv - 0.28 * hu, 0.0, 1.0)[..., None]
        hair_buf = (hair_deep * (1.0 - h_lit_k) + hair_mid * h_lit_k).astype(np.float32)

        rng_hr = np.random.default_rng(2405041)
        for hi in range(28):
            vh0 = float(rng_hr.uniform(0.02, 0.80))
            vh1 = min(1.04, vh0 + float(rng_hr.uniform(0.18, 0.44)))
            uh0 = float(rng_hr.uniform(0.00, 0.62))
            uh1 = float(np.clip(uh0 + rng_hr.uniform(0.24, 0.56), 0.12, 1.06))
            tier = hi % 3
            col_h = hair_deep if tier == 0 else (hair_mid if tier == 1 else hair_sheen)
            alp_h = 0.94 if tier < 2 else 0.76
            hw_h = float(rng_hr.uniform(4.4, 8.8)) * s
            sag_h = float(rng_hr.uniform(4.2, 11.4)) * s
            b_arr_h = flat_b if (hi % 3 == 0) else sw_b
            v_arr_h = flat_v if (hi % 3 == 0) else sw_v
            bi = hi % len(b_arr_h)
            draw_curved_stroke(
                hair_buf,
                hr_x0 + uh0 * hr_w, hr_y0 + vh0 * hr_h,
                hr_x0 + uh1 * hr_w, hr_y0 + vh1 * hr_h,
                sag_h, hw_h, b_arr_h[bi], col_h, None, alp_h,
                val_mod_tex=(v_arr_h[bi] if v_arr_h is not None else None), val_strength=0.064,
            )

        # Round 42 + 43: Subtle, painterly warm sepia-indigo / slate-navy gouache rim highlight blended
        # naturally along the upper hair crown flow (zero thin bright whitish-grey scratch line!)
        crown_rim_m = is_hair & (dist_in <= 7.8 * s) & (hv < 0.40) & (hu < 0.72)
        if np.any(crown_rim_m):
            rk_h = np.clip((7.8 * s - dist_in[crown_rim_m]) / (7.8 * s), 0.0, 1.0) ** 1.25
            ul_w = np.clip(1.0 - hv[crown_rim_m] / 0.40, 0.0, 1.0) * np.clip(1.0 - hu[crown_rim_m] / 0.76, 0.16, 1.0)
            rim_blend = np.clip(rk_h * (0.34 + 0.32 * ul_w), 0.0, 0.56)[:, None]
            rim_tint = (
                hair_sepia_nav[None, :] * (1.0 - 0.42 * ul_w[:, None])
                + hair_rim_umber[None, :] * (0.42 * ul_w[:, None])
            )
            hair_buf[crown_rim_m] = hair_buf[crown_rim_m] * (1.0 - rim_blend) + rim_tint * rim_blend

        # Round 63 + Round 77 + Round 109 + Round 118: Soft sunlit rim strands & natural sunlit slate-indigo
        # sheen sweeping cleanly along the upper-right contour of Amy's reclining dark hair bob!
        c_r109_hair_slate_mid = np.array([0.228, 0.308, 0.448], dtype=np.float32)  # #3A4E72 cool slate-blue sunlit flat-brush hair sheen
        c_r109_hair_slate_hi  = np.array([0.314, 0.404, 0.556], dtype=np.float32)  # #50678E luminous upper-crown cool slate-blue highlight
        c_r118_hair_ur_sheen  = np.array([0.342, 0.436, 0.592], dtype=np.float32)  # #576F97 Round 118 natural sunlit slate-indigo UR contour sheen
        c_r122_hair_sepia_rim = np.array([0.416, 0.438, 0.512], dtype=np.float32)  # #6A7083 Round 122 subtle backlit warm-slate/sepia UR bob contour sheen
        # Subtle contour-hugging sunlit slate-indigo + backlit warm-slate/sepia sheen along the upper-right bob arc (strictly inside is_hair!)
        ur_hair_contour_m = is_hair & (dist_in <= 11.5 * s) & (hv < 0.48) & (hu > 0.24)
        if np.any(ur_hair_contour_m):
            rk_ur = np.clip((11.5 * s - dist_in[ur_hair_contour_m]) / (11.5 * s), 0.0, 1.0) ** 1.15
            arc_w = np.clip((hu[ur_hair_contour_m] - 0.24) / 0.56, 0.0, 1.0) * np.clip((0.48 - hv[ur_hair_contour_m]) / 0.42, 0.0, 1.0)
            ur_sh_b = np.clip(rk_ur * (0.22 + 0.32 * arc_w), 0.0, 0.48)[:, None]
            hair_buf[ur_hair_contour_m] = hair_buf[ur_hair_contour_m] * (1.0 - ur_sh_b) + c_r118_hair_ur_sheen[None, :] * ur_sh_b
        ur_sepia_edge_m = is_hair & (dist_in <= 8.6 * s) & (hv < 0.44) & (hu > 0.32)
        if np.any(ur_sepia_edge_m):
            rk_sp = np.clip((8.6 * s - dist_in[ur_sepia_edge_m]) / (8.6 * s), 0.0, 1.0) ** 1.20
            sp_w = np.clip((hu[ur_sepia_edge_m] - 0.32) / 0.52, 0.0, 1.0) * np.clip((0.44 - hv[ur_sepia_edge_m]) / 0.38, 0.0, 1.0)
            sp_b = np.clip(rk_sp * (0.18 + 0.28 * sp_w), 0.0, 0.40)[:, None]
            hair_buf[ur_sepia_edge_m] = hair_buf[ur_sepia_edge_m] * (1.0 - sp_b) + c_r122_hair_sepia_rim[None, :] * sp_b
        # Round 126: Subtly soften dark indigo-charcoal outer hair contour with warm backlit olive-sepia edge bounce
        # so Amy's head feels cradled by the backlit meadow (strictly inside is_hair & away from cheek junction!)
        c_r126_hair_olive_sepia = np.array([0.448, 0.442, 0.312], dtype=np.float32)  # #727150 warm backlit olive-sepia edge bounce
        outer_olive_bounce_m = is_hair & (dist_in <= 7.2 * s) & (hu > 0.28)
        if np.any(outer_olive_bounce_m):
            rk_ob = np.clip((7.2 * s - dist_in[outer_olive_bounce_m]) / (7.2 * s), 0.0, 1.0) ** 1.35
            ob_w = np.clip((hu[outer_olive_bounce_m] - 0.28) / 0.56, 0.0, 1.0)
            ob_b = np.clip(rk_ob * (0.14 + 0.22 * ob_w), 0.0, 0.34)[:, None]
            hair_buf[outer_olive_bounce_m] = hair_buf[outer_olive_bounce_m] * (1.0 - ob_b) + c_r126_hair_olive_sepia[None, :] * ob_b
        # Round 134: Crisp warm golden-ochre backlit rim stroke (#C89F4E / #B4893E) along the top crown and
        # upper-right shoulder contour of Amy's dark indigo hair (strictly inside is_hair, face 100% untouched!)
        c_r134_hair_gold_hi = np.array([0.784, 0.624, 0.306], dtype=np.float32)  # #C89F4E warm golden-ochre backlit hair rim
        c_r134_hair_gold_lo = np.array([0.706, 0.537, 0.243], dtype=np.float32)  # #B4893E rich golden-ochre backlit contour
        r134_gold_rim_m = is_hair & (dist_in <= 5.4 * s) & (hv < 0.44) & (hu > 0.06)
        if np.any(r134_gold_rim_m):
            rk_g = np.clip((5.4 * s - dist_in[r134_gold_rim_m]) / (5.4 * s), 0.0, 1.0) ** 1.40
            g_arc = np.clip((0.44 - hv[r134_gold_rim_m]) / 0.36, 0.0, 1.0) * np.clip((hu[r134_gold_rim_m] - 0.06) / 0.32, 0.25, 1.0)
            g_blend = np.clip(rk_g * (0.28 + 0.34 * g_arc), 0.0, 0.58)[:, None]
            g_col = c_r134_hair_gold_lo[None, :] * (1.0 - 0.55 * rk_g[:, None]) + c_r134_hair_gold_hi[None, :] * (0.55 * rk_g[:, None])
            hair_buf[r134_gold_rim_m] = hair_buf[r134_gold_rim_m] * (1.0 - g_blend) + g_col * g_blend
        for ri, (ru0, rv0, ru1, rv1, rhw, ralp, rc0, rc1) in enumerate([
            (0.03, 0.05, 0.62, 0.16, 5.4, 0.44, hair_rim_gold,         hair_sepia_nav),
            (0.08, 0.04, 0.74, 0.24, 4.8, 0.52, hair_rim_umber,        hair_mid),
            (0.04, 0.13, 0.50, 0.34, 4.4, 0.48, hair_rim_umber,        hair_sheen),
            (0.14, 0.08, 0.68, 0.28, 4.0, 0.46, hair_rim_umber,        hair_mid),
            (0.06, 0.05, 0.60, 0.18, 5.8, 0.50, c_r109_hair_slate_hi,  c_r109_hair_slate_mid),
            (0.14, 0.09, 0.72, 0.26, 5.2, 0.46, c_r109_hair_slate_mid, hair_sheen),
            (0.10, 0.15, 0.64, 0.32, 4.6, 0.42, c_r109_hair_slate_hi,  c_r109_hair_slate_mid),
            (0.32, 0.06, 0.86, 0.30, 5.6, 0.44, c_r118_hair_ur_sheen,  c_r109_hair_slate_mid),
            (0.42, 0.12, 0.90, 0.38, 4.8, 0.38, c_r118_hair_ur_sheen,  hair_sheen),
            (0.38, 0.05, 0.88, 0.28, 4.6, 0.36, c_r122_hair_sepia_rim, c_r118_hair_ur_sheen),
            (0.48, 0.11, 0.92, 0.36, 4.2, 0.32, c_r122_hair_sepia_rim, hair_rim_umber),
            (0.56, 0.18, 0.96, 0.56, 3.8, 0.26, c_r126_hair_olive_sepia, hair_rim_umber),
            (0.54, 0.62, 0.92, 0.88, 3.6, 0.24, c_r126_hair_olive_sepia, hair_sepia_nav),
            # Round 134: Crisp warm golden-ochre backlit rim strokes along top crown & upper-right shoulder contour
            (0.08, 0.03, 0.56, 0.11, 2.8, 0.66, c_r134_hair_gold_hi,   c_r134_hair_gold_lo),
            (0.46, 0.07, 0.84, 0.24, 2.6, 0.62, c_r134_hair_gold_hi,   c_r134_hair_gold_lo),
            (0.72, 0.19, 0.94, 0.42, 2.4, 0.52, c_r134_hair_gold_lo,   c_r126_hair_olive_sepia),
            # Round 138: Subtle deep-indigo gouache crown contour (#1B2742 / #28375A) nesting Amy's dark hair organically in the grass
            (0.06, 0.06, 0.52, 0.16, 3.2, 0.48, np.array([0.106, 0.153, 0.259], dtype=np.float32), np.array([0.157, 0.216, 0.353], dtype=np.float32)),
            (0.42, 0.10, 0.82, 0.30, 3.0, 0.44, np.array([0.106, 0.153, 0.259], dtype=np.float32), np.array([0.157, 0.216, 0.353], dtype=np.float32)),
            # Round 144: Subtle cool-slate sky-bounce rim stroke (#3B465B) along the upper crown/temple of Amy's
            # dark indigo-charcoal hair (#1E2430), strictly inside is_hair
            (0.04, 0.04, 0.44, 0.12, 3.8, 0.56, np.array([0.231, 0.275, 0.357], dtype=np.float32), np.array([0.118, 0.141, 0.188], dtype=np.float32)),
            (0.32, 0.06, 0.74, 0.22, 3.4, 0.52, np.array([0.231, 0.275, 0.357], dtype=np.float32), np.array([0.118, 0.141, 0.188], dtype=np.float32)),
            # Round 154: Fuller, softer broad-brush dark indigo-charcoal hair silhouette (#1B2336 / #242F46)
            # wrapping cleanly under Amy's tilted chin/neck + subtle cool-slate crown sheen (#4E6486 / #5E769C)
            (0.02, 0.56, 0.42, 0.90, 7.6, 0.78, np.array([0.106, 0.137, 0.212], dtype=np.float32), np.array([0.141, 0.184, 0.275], dtype=np.float32)),
            (0.14, 0.64, 0.58, 0.95, 7.2, 0.76, np.array([0.106, 0.137, 0.212], dtype=np.float32), np.array([0.141, 0.184, 0.275], dtype=np.float32)),
            (0.32, 0.60, 0.76, 0.92, 6.8, 0.74, np.array([0.141, 0.184, 0.275], dtype=np.float32), np.array([0.106, 0.137, 0.212], dtype=np.float32)),
            (0.06, 0.08, 0.48, 0.20, 4.8, 0.44, np.array([0.306, 0.392, 0.525], dtype=np.float32), np.array([0.369, 0.463, 0.612], dtype=np.float32)),
            (0.28, 0.10, 0.72, 0.28, 4.4, 0.40, np.array([0.369, 0.463, 0.612], dtype=np.float32), np.array([0.306, 0.392, 0.525], dtype=np.float32)),
        ]):
            use_flat_r109 = (ri >= 4)
            b_arr_r = flat_b if use_flat_r109 else sw_b
            v_arr_r = flat_v if use_flat_r109 else sw_v
            bi = (ri + 3) % len(b_arr_r)
            draw_curved_stroke(
                hair_buf,
                hr_x0 + ru0 * hr_w, hr_y0 + rv0 * hr_h,
                hr_x0 + ru1 * hr_w, hr_y0 + rv1 * hr_h,
                4.5 * s, rhw * s, b_arr_r[bi], rc0, rc1, ralp,
                val_mod_tex=(v_arr_r[bi] if v_arr_r is not None else None), val_strength=0.058 if use_flat_r109 else 0.050,
            )

        # Fill all hair pixels cleanly first (prevents any black seam!), then apply Round 47 clean painterly
        # anti-aliased blending strictly across the cheek/jawline-to-hair junction (normalized against
        # skin_aa so outer hair silhouette stays 100% solid hair with zero detached islands!).
        char_buf[is_hair] = np.clip(hair_buf[is_hair], 0.04, 0.958)
        hair_aa = is_hair.astype(np.float32)
        skin_aa = is_head_skin.astype(np.float32)
        for _ in range(3):
            p_ha = np.pad(hair_aa, 1, mode="edge")
            hair_aa = (
                p_ha[:-2, :-2] + 2.0 * p_ha[:-2, 1:-1] + p_ha[:-2, 2:]
                + 2.0 * p_ha[1:-1, :-2] + 4.0 * p_ha[1:-1, 1:-1] + 2.0 * p_ha[1:-1, 2:]
                + p_ha[2:, :-2] + 2.0 * p_ha[2:, 1:-1] + p_ha[2:, 2:]
            ) / 16.0
            p_sa = np.pad(skin_aa, 1, mode="edge")
            skin_aa = (
                p_sa[:-2, :-2] + 2.0 * p_sa[:-2, 1:-1] + p_sa[:-2, 2:]
                + 2.0 * p_sa[1:-1, :-2] + 4.0 * p_sa[1:-1, 1:-1] + 2.0 * p_sa[1:-1, 2:]
                + p_sa[2:, :-2] + 2.0 * p_sa[2:, 1:-1] + p_sa[2:, 2:]
            ) / 16.0
        hs_sum = hair_aa + skin_aa
        hair_frac = np.where(hs_sum > 1e-4, hair_aa / np.maximum(hs_sum, 1e-4), 0.0).astype(np.float32)
        junction_m = (is_head_skin | is_hair) & (skin_aa > 0.02) & (hair_aa > 0.02)
        if np.any(junction_m):
            a_jm = hair_frac[junction_m, None]
            char_buf[junction_m] = np.clip(
                skin_buf[junction_m] * (1.0 - a_jm) + hair_buf[junction_m] * a_jm,
                0.04, 0.958,
            )

        # Round 47: 3 delicate curved dark-indigo / warm sepia-indigo hair strands gracefully framing the
        # back edge of Amy's cheek & jawline — strictly rooted inside the dark hair cap with continuous
        # tapered strokes (zero detached bristle dots, sunlit face 100% clear!)
        cheek_strand_specs = [
            # (u0, v0, u1, v1, sag_px, hw_px, col0, col1, alp)
            (0.720, 0.664 + v_lift, 0.716, 0.726 + v_lift, -2.2, 2.4, hair_deep,      hair_sepia_nav, 0.80),
            (0.724, 0.722 + v_lift, 0.714, 0.786 + v_lift,  2.0, 2.2, hair_deep,      hair_rim_umber, 0.76),
            (0.718, 0.778 + v_lift, 0.696, 0.832 + v_lift,  2.4, 2.4, hair_deep,      hair_mid,       0.80),
        ]
        strand_tmp = char_buf.copy()
        for cs_i, (cu0, cv0, cu1, cv1, csag, chw, cc0, cc1, calp) in enumerate(cheek_strand_specs):
            bi_cs = cs_i % len(flat_b)
            draw_curved_stroke(
                strand_tmp,
                cu0 * W - bx0, cv0 * H - by0,
                cu1 * W - bx0, cv1 * H - by0,
                csag * s, chw * s, flat_b[bi_cs], cc0, cc1, calp,
                val_mod_tex=(flat_v[bi_cs] if flat_v is not None else None), val_strength=0.032,
                capillary_rim=0.0,
            )
        # Keep framing strands strictly attached to the rooted hair mass (guarantees zero detached cheek specks!)
        hair_prox = np.clip(hair_frac * 2.4, 0.0, 1.0)[..., None]
        char_buf = np.clip(char_buf * (1.0 - hair_prox) + strand_tmp * hair_prox, 0.04, 0.958)

    # 5) Clean sub-pixel cold-press-tooth-modulated silhouette feathering (zero stair-stepping, zero boil!)
    soft_sub = sub_m.astype(np.float32)
    for _ in range(2):
        p_sm = np.pad(soft_sub, 1, mode="edge")
        soft_sub = (
            p_sm[:-2, :-2] + p_sm[:-2, 1:-1] + p_sm[:-2, 2:]
            + p_sm[1:-1, :-2] + 2.0 * p_sm[1:-1, 1:-1] + p_sm[1:-1, 2:]
            + p_sm[2:, :-2] + p_sm[2:, 1:-1] + p_sm[2:, 2:]
        ) / 10.0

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
    tooth_feath = (
        0.50 * np.sin(xx_s * (0.42 * inv_s) + yy_s * (0.31 * inv_s))
        + 0.32 * np.cos(xx_s * (0.79 * inv_s) - yy_s * (0.67 * inv_s) + 1.1)
        + 0.18 * np.sin(xx_s * (1.35 * inv_s) + yy_s * (1.18 * inv_s) - 0.6)
    ).astype(np.float32)
    dist_organic = np.maximum(0.0, dist_pad + (tooth_feath * 0.70) * s)
    edge_soft = np.clip(dist_organic / max(3.6 * s, 1.0), 0.0, 1.0)
    a_core = np.clip(0.36 + 0.64 * (edge_soft ** 0.80), 0.0, 1.0)
    a_aa = np.clip((soft_sub ** 1.05) * (0.92 + 0.14 * tooth_feath), 0.0, 1.0)
    a_comp_pad = np.where(
        filled_pad,
        np.where(sub_m & (dist_pad >= 3.0 * s), 1.0, np.minimum(a_aa, a_core)),
        0.0,
    ).astype(np.float32)
    dst_pad = canvas[sy0:sy1, sx0:sx1]
    dst_pad[:] = dst_pad * (1.0 - a_comp_pad[..., None]) + char_pad * a_comp_pad[..., None]

    # 6) Fuller flowing dark-indigo hair locks wrapping BOTH upper-right crown & lower-right underside
    #    resting in the tall golden-olive grass + soft backlit rim-strands & gentle on-2s breeze wisps!
    spilling_locks = [
        # (u0, v0, u1, v1, sag_px, hw_px, col0, col1, alp, flutter_w)
        (0.718, 0.644 + v_lift, 0.798, 0.688 + v_lift, -5.2, 6.4, hair_deep,      hair_sepia_nav, 0.88, 1.45),
        (0.732, 0.672 + v_lift, 0.832, 0.718 + v_lift, -5.0, 6.8, hair_mid,       hair_sheen,     0.90, 1.55),
        (0.744, 0.708 + v_lift, 0.862, 0.760 + v_lift,  4.2, 7.0, hair_deep,      hair_mid,       0.92, 1.35),
        (0.748, 0.748 + v_lift, 0.882, 0.806 + v_lift,  5.5, 7.2, hair_deep,      hair_mid,       0.92, 1.25),
        (0.742, 0.788 + v_lift, 0.888, 0.854 + v_lift,  6.2, 7.0, hair_mid,       hair_deep,      0.90, 1.10),
        (0.728, 0.824 + v_lift, 0.870, 0.896 + v_lift,  6.0, 6.6, hair_deep,      hair_sheen,     0.88, 0.95),
        (0.710, 0.850 + v_lift, 0.838, 0.924 + v_lift,  5.5, 6.2, hair_deep,      hair_mid,       0.86, 0.85),
        (0.695, 0.842 + v_lift, 0.792, 0.916 + v_lift,  5.0, 6.0, hair_deep,      hair_mid,       0.86, 0.80),
        (0.724, 0.644 + v_lift, 0.680, 0.674 + v_lift, -4.4, 5.6, hair_deep,      hair_mid,       0.92, 2.20),
        (0.732, 0.662 + v_lift, 0.690, 0.700 + v_lift, -4.0, 5.0, hair_mid,       hair_sheen,     0.90, 2.30),
        (0.728, 0.714 + v_lift, 0.772, 0.756 + v_lift,  3.8, 5.4, hair_mid,       hair_sheen,     0.88, 2.25),
        (0.722, 0.748 + v_lift, 0.766, 0.796 + v_lift,  4.4, 5.2, hair_deep,      hair_sheen,     0.88, 2.15),
        (0.734, 0.768 + v_lift, 0.788, 0.818 + v_lift,  4.8, 4.8, hair_rim_umber, hair_sheen,     0.72, 2.45),
        (0.714, 0.642 + v_lift, 0.790, 0.674 + v_lift, -4.5, 4.6, hair_sepia_nav, hair_mid,       0.52, 1.25),
        (0.730, 0.668 + v_lift, 0.822, 0.706 + v_lift, -4.0, 4.4, hair_rim_umber, hair_mid,       0.46, 1.30),
        (0.774, 0.696 + v_lift, 0.868, 0.716 + v_lift, -5.2, 2.3, hair_deep,     hair_sheen,    0.84, 1.12),
        (0.790, 0.752 + v_lift, 0.896, 0.782 + v_lift,  4.8, 2.2, hair_mid,      hair_sheen,    0.82, 1.18),
        (0.784, 0.816 + v_lift, 0.898, 0.862 + v_lift,  5.0, 2.1, hair_deep,     hair_mid,      0.80, 1.10),
        # Round 146: Subtle dark indigo-navy hair strands (#151E34 -> #24314E) feathering organically into surrounding grass shadow
        (0.796, 0.684 + v_lift, 0.892, 0.712 + v_lift, -4.4, 2.0, np.array([0.082, 0.118, 0.204], dtype=np.float32), np.array([0.141, 0.192, 0.306], dtype=np.float32), 0.72, 1.05),
        (0.808, 0.736 + v_lift, 0.912, 0.774 + v_lift,  4.2, 1.9, np.array([0.082, 0.118, 0.204], dtype=np.float32), np.array([0.141, 0.192, 0.306], dtype=np.float32), 0.68, 1.08),
        (0.792, 0.798 + v_lift, 0.908, 0.854 + v_lift,  4.6, 1.9, np.array([0.082, 0.118, 0.204], dtype=np.float32), np.array([0.141, 0.192, 0.306], dtype=np.float32), 0.66, 0.96),
        (0.768, 0.848 + v_lift, 0.876, 0.916 + v_lift,  4.8, 1.8, np.array([0.082, 0.118, 0.204], dtype=np.float32), np.array([0.141, 0.192, 0.306], dtype=np.float32), 0.64, 0.88),
        # Round 148: Soft cool-slate sheen strokes (#364664 -> #4B5D7E) tracing the sunlit upper crown & waves of Amy's dark hair
        (0.742, 0.660 + v_lift, 0.846, 0.692 + v_lift, -4.2, 2.6, np.array([0.212, 0.275, 0.392], dtype=np.float32), np.array([0.294, 0.365, 0.494], dtype=np.float32), 0.54, 1.06),
        (0.758, 0.714 + v_lift, 0.868, 0.754 + v_lift,  3.8, 2.4, np.array([0.212, 0.275, 0.392], dtype=np.float32), np.array([0.294, 0.365, 0.494], dtype=np.float32), 0.48, 1.02),
        (0.754, 0.778 + v_lift, 0.862, 0.828 + v_lift,  4.2, 2.2, np.array([0.165, 0.220, 0.335], dtype=np.float32), np.array([0.255, 0.322, 0.445], dtype=np.float32), 0.46, 0.94),
        # Round 150: Tightened painted dark-indigo hair lock silhouette (#121A2E -> #1D2944) cleanly framing crown & lower edge against grass
        (0.726, 0.652 + v_lift, 0.824, 0.690 + v_lift, -3.6, 4.4, np.array([0.071, 0.102, 0.180], dtype=np.float32), np.array([0.114, 0.161, 0.267], dtype=np.float32), 0.84, 1.02),
        (0.746, 0.706 + v_lift, 0.862, 0.756 + v_lift,  3.4, 4.6, np.array([0.071, 0.102, 0.180], dtype=np.float32), np.array([0.114, 0.161, 0.267], dtype=np.float32), 0.86, 0.98),
        (0.742, 0.776 + v_lift, 0.868, 0.838 + v_lift,  4.0, 4.4, np.array([0.071, 0.102, 0.180], dtype=np.float32), np.array([0.114, 0.161, 0.267], dtype=np.float32), 0.84, 0.92),
        (0.718, 0.834 + v_lift, 0.842, 0.902 + v_lift,  4.2, 4.0, np.array([0.071, 0.102, 0.180], dtype=np.float32), np.array([0.114, 0.161, 0.267], dtype=np.float32), 0.82, 0.86),
    ]
    for li, (u0_h, v0_h, u1_h, v1_h, sag_h, hw_h, c0_h, c1_h, alp_h, fl_w) in enumerate(spilling_locks):
        ph_h = 0.78 * li + 0.45
        fl_h = (12.4 * s * fl_w) * (0.72 * math.sin(t_8fps * 4.6 + ph_h) + 0.34 * math.sin(t_8fps * 7.8 + ph_h * 1.4 - 0.5))
        x0_h = u0_h * float(W)
        y0_h = v0_h * float(H)
        x1_h = u1_h * float(W) + fl_h * 0.85
        y1_h = v1_h * float(H) + fl_h * 0.42
        bi_h = (li + 1) % len(sw_b)
        draw_curved_stroke(
            canvas, x0_h, y0_h, x1_h, y1_h,
            sag_h * s + 0.32 * fl_h, hw_h * s, sw_b[bi_h], c0_h, c1_h, alp_h,
            val_mod_tex=(sw_v[bi_h] if sw_v is not None else None), val_strength=0.048,
            capillary_rim=0.0, canvas_tooth=0.14,
        )

    # 7) Subtle grass-tuck integration along the lower dress hem (strictly left of neck/face!)
    rng_tk = np.random.default_rng(2405052)
    for ti in range(8):
        u_t = float(rng_tk.uniform(0.11, 0.54))
        gx0 = u_t * float(W)
        gy0 = float(rng_tk.uniform(0.91, 0.99)) * float(H)
        lean_t = math.radians(18.0 + float(rng_tk.uniform(-14.0, 18.0)))
        len_t = float(rng_tk.uniform(32.0, 58.0)) * s
        ph_t = u_t * 5.4 + 4.4 + 0.2 * ti
        sw_t = (4.0 * s) * (0.72 * math.sin(t_8fps * 4.6 + ph_t) + 0.34 * math.sin(t_8fps * 7.8 + ph_t * 1.4 - 0.6))
        gx1 = gx0 + math.sin(lean_t) * len_t + sw_t
        gy1 = gy0 - math.cos(lean_t) * len_t
        bi = ti % len(sw_b)
        draw_curved_stroke(
            canvas, gx0, gy0, gx1, gy1,
            len_t * 0.18 + 0.2 * sw_t, float(rng_tk.uniform(4.2, 7.0)) * s,
            sw_b[bi], _C_MOSS_MID, _C_SUN_LO, 0.88,
            val_mod_tex=(sw_v[bi] if sw_v is not None else None), val_strength=0.060,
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
    """Render full native canvas (720p or working res) for 05-03a with Round 23:
      - Smooth on-2s (12fps) root-anchored cantilever-beam wind physics across ALL 3 depth tiers
        (horizon crest, mid-meadow around Amy, and foreground hero botanical blades)
      - Continuous lush meadow bed of broad arching & drooping tapered ribbon blades with mid-rib
        light/shadow split, sparse white wildflowers & wispy seed-heads (ZERO stiff vertical brooms!)
      - Clean sculpted blocky cumulus clouds & cerulean dry-brush sky + unobstructed Amy face/cheek
      - Strictly locked paper tooth & bit-exact held pairs (f24=132==133, 138==139, etc.).
    """
    s = float(H) / 720.0
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    char_mask = (obj_id == 9)
    amy_top = _compute_amy_top_profile(char_mask)

    # Round 23: Upgrade 05-03a grass wind updates to smooth on-2s (12fps) across the entire shot!
    # Every even/odd pair (132==133, 134==135, 136==137, 138==139, ...) is bit-exact (zero boiling!).
    local_f = max(0, int(f24) - 132)
    step_12fps = local_f // 2
    step_8fps = max(0, min(7, local_f // 3))
    t_wind = float(step_12fps * 2) / 24.0  # 0.000, 0.0833, 0.1667, 0.2500, ..., 0.9167s
    if step_12fps < 3:
        gust_settle = 1.00 if step_12fps == 0 else (0.56 if step_12fps == 1 else 0.22)
        cam_settle_dx = (-7.5 if step_12fps == 0 else (-3.4 if step_12fps == 1 else -1.0)) * s
        cam_settle_dy = (-2.2 if step_12fps == 0 else (-0.9 if step_12fps == 1 else -0.2)) * s
    else:
        gust_settle = 0.05 if step_12fps == 3 else 0.0
        cam_settle_dx = 0.0
        cam_settle_dy = 0.0
    cloud_dx = float(step_12fps) * 1.9 * s + cam_settle_dx * 0.45

    # Build strict face/cheek/neck exclusion mask using Round 27 sculpted anime silhouette so Amy's
    # enlarged sunlit face, cheek, chin & tucked neck stay 100% unobstructed by foreground reed blades!
    # Round 93: Remove the rectangular x >= 0.54*W vertical clipping wall over Amy's white dress so
    # dress-tuck grass blades taper organically across the dress edge with zero straight cutoff!
    yy_fc, xx_fc = np.mgrid[0:H, 0:W].astype(np.float32)
    am_excl = build_amy_reclining_anime_masks(W, H)
    face_excl_mask = (
        am_excl["head_skin_mask"]
        | am_excl["neck_mask"]
        | (
            (xx_fc >= 0.588 * float(W))
            & (xx_fc <= 0.72 * float(W))
            & (yy_fc >= 0.58 * float(H))
            & (yy_fc <= 0.872 * float(H))
            & (~am_excl["hair_mask"])
            & (~am_excl["dress_mask"])
        )
    )

    # Round 114: Dilated hair + face exclusion mask so ZERO wildflower dabs or pollen specks ever land on
    # Amy's dark-indigo hair or sunlit cheek/face (eliminates stray white specks over hair at 200% macro!)
    hair_excl_dil = am_excl["hair_mask"].copy()
    for _ in range(max(3, int(round(4.0 * s)))):
        hd = hair_excl_dil.copy()
        hd[1:, :] |= hair_excl_dil[:-1, :]
        hd[:-1, :] |= hair_excl_dil[1:, :]
        hd[:, 1:] |= hair_excl_dil[:, :-1]
        hd[:, :-1] |= hair_excl_dil[:, 1:]
        hair_excl_dil = hd
    wildflower_excl_mask = face_excl_mask | hair_excl_dil

    def _draw_feathered_gouache_wildflower(
        dst: np.ndarray, cx_w: float, cy_w: float, r_base: float, ang0: float,
        seed_f: float, col_petal: np.ndarray, col_center: np.ndarray,
        excl_m: np.ndarray | None = None, draw_calyx: bool = False,
        col_calyx: np.ndarray | None = None, force_n_pet: int | None = None,
        crisp_4petal: bool = False,
    ):
        """Round 114 + Round 128: Softly feathered 3-4px painterly cream-ivory gouache wildflower dab (#FBF7EC / #FAF8EE
        with subtle warm-ochre center), strictly masked outside Amy's hair & face masks (zero blocky 2px square flecks!)."""
        r_eff = float(np.clip(r_base, 3.1 * s, 5.4 * s))
        rmax_i = int(math.ceil(r_eff * 2.15)) + 2
        ix0 = max(0, int(math.floor(cx_w)) - rmax_i)
        ix1 = min(W, int(math.ceil(cx_w)) + rmax_i + 1)
        iy0 = max(0, int(math.floor(cy_w)) - rmax_i)
        iy1 = min(H, int(math.ceil(cy_w)) + rmax_i + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        xs_f = np.arange(ix0, ix1, dtype=np.float32) + 0.5 - float(cx_w)
        ys_f = np.arange(iy0, iy1, dtype=np.float32) + 0.5 - float(cy_w)
        xx_f, yy_f = np.meshgrid(xs_f, ys_f)
        if excl_m is not None:
            allow = (~excl_m[iy0:iy1, ix0:ix1]).astype(np.float32)
            if float(allow.max()) <= 0.0:
                return
        else:
            allow = 1.0
        # Subtle olive calyx shadow tucked slightly below-right for natural depth on sunlit grass
        if draw_calyx and col_calyx is not None:
            r_cal = np.sqrt(((xx_f - 0.9 * s) / (r_eff * 1.12)) ** 2 + ((yy_f - 1.2 * s) / (r_eff * 0.92)) ** 2)
            a_cal = (np.exp(-(r_cal ** 2.1)) * 0.38 * allow)[..., None].astype(np.float32)
            dst[iy0:iy1, ix0:ix1] = dst[iy0:iy1, ix0:ix1] * (1.0 - a_cal) + col_calyx[None, None, :] * a_cal
        # 4-5 softly feathered organic radial gouache petal lobes (or crisp 4-petal Round 128 blossom!)
        n_pet = int(force_n_pet) if force_n_pet is not None else (4 + (int(round(abs(seed_f * 7.0))) % 2))
        pet_cov = np.zeros_like(xx_f, dtype=np.float32)
        for pi_w in range(n_pet):
            pa = ang0 + (2.0 * math.pi * float(pi_w) / float(n_pet)) + (0.14 if crisp_4petal else 0.24) * math.sin(seed_f * 1.7 + pi_w * 2.1)
            p_off = r_eff * ((0.52 if crisp_4petal else 0.42) + 0.10 * math.cos(seed_f * 1.3 + pi_w * 1.9))
            pcx = math.cos(pa) * p_off
            pcy = math.sin(pa) * p_off * 0.86
            ca_p, sa_p = math.cos(pa), math.sin(pa)
            dx_p = xx_f - pcx
            dy_p = yy_f - pcy
            lx_p = (dx_p * ca_p + dy_p * sa_p) / max(r_eff * (0.66 if crisp_4petal else 0.72), 1.25)
            ly_p = (-dx_p * sa_p + dy_p * ca_p) / max(r_eff * (0.48 if crisp_4petal else 0.56), 1.05)
            lobe_a = np.exp(-((lx_p * lx_p + ly_p * ly_p) ** (1.42 if crisp_4petal else 1.18)))
            pet_cov = np.maximum(pet_cov, lobe_a)
        # Soft feathering curve: opaque cream-ivory core tapering smoothly over ~1.4px edge
        pet_a = (np.clip(pet_cov * (1.14 if crisp_4petal else 1.06), 0.0, 0.96 if crisp_4petal else 0.94) * allow)[..., None].astype(np.float32)
        dst[iy0:iy1, ix0:ix1] = dst[iy0:iy1, ix0:ix1] * (1.0 - pet_a) + col_petal[None, None, :] * pet_a
        # Subtle warm-ochre center dab
        r_ctr = np.sqrt((xx_f / max(r_eff * 0.42, 0.92)) ** 2 + (yy_f / max(r_eff * 0.36, 0.82)) ** 2)
        ctr_a = (np.exp(-(r_ctr ** 2.2)) * 0.82 * allow)[..., None].astype(np.float32)
        dst[iy0:iy1, ix0:ix1] = dst[iy0:iy1, ix0:ix1] * (1.0 - ctr_a) + col_center[None, None, :] * ctr_a

    # Layer 1: Unified dry-brush gouache sky + sculpted blocky cumulus clouds gliding gently rightward
    _paint_painterly_sky_and_clouds(canvas, W, H, sky, brushes, amy_top, cloud_dx, draw_curved_stroke)

    rib_strokes, horizon_blades, bg_items, fg_items = _build_painterly_meadow_data(W, H, amy_top)

    g_deep = _C_MOSS_DEEP
    g_dk   = _C_MOSS_MID
    g_mid  = _C_MEADOW_GREEN * 0.52 + _C_MEADOW_FRESH * 0.48
    g_lit  = _C_SUN_LO * 0.50 + _C_SUN_HI * 0.50
    fl_w   = pal.FLOWER_WHITE.astype(np.float32)
    fl_c   = pal.FLOWER_CORE.astype(np.float32)

    sw_b = brushes["sweep"]
    sw_v = brushes.get("sweep_val")
    br_b = brushes.get("broad_drag", sw_b)
    br_v = brushes.get("broad_drag_val", sw_v)
    fp_b = brushes["flower_petal"]
    fc_b = brushes["flower_core"]
    sky_hor = sky["horizon"].astype(np.float32)

    # Layer 2A: Sweeping hog-bristle hillside foundation strokes coupled to travelling wind wave
    for (_, xc, yc, ang, L, hw, sag, tone, d_f, b_idx, c_jit) in rib_strokes:
        u_r = xc / max(float(W), 1.0)
        ph_r = 4.20 * u_r + 2.40 * d_f - 5.40 * t_wind
        wave_r = 0.68 * math.sin(ph_r) + 0.32 * math.sin(0.62 * 4.20 * u_r + 0.85 * 2.40 * d_f - 3.35 * t_wind + 0.85)
        sw_r = (3.0 + 7.5 * d_f) * s * wave_r - (9.5 * d_f * s * gust_settle)
        ux, uy = math.cos(ang), math.sin(ang)
        x0 = xc - 0.5 * L * ux
        y0 = yc - 0.5 * L * uy
        x1 = xc + 0.5 * L * ux + sw_r
        y1 = yc + 0.5 * L * uy
        # Sunlit sheen lift as travelling wind wave bends grass blades toward the sun
        tone_w = float(np.clip(tone + 0.16 * wave_r, 0.03, 1.0))
        if tone_w < 0.34:
            kt = tone_w / 0.34
            col = g_deep * (1.0 - kt) + g_dk * kt
        elif tone_w < 0.66:
            kt = (tone_w - 0.34) / 0.32
            col = g_dk * (1.0 - kt) + g_mid * kt
        else:
            kt = (tone_w - 0.66) / 0.34
            col = g_mid * (1.0 - kt) + (_C_OCHRE_MID * 0.55 + g_lit * 0.45) * kt
        dv_r = (tone_w - 0.50) * 0.12 + c_jit * 1.4
        col = pal.apply_painterly_temp_shift(col, dv_r, temp_strength=0.40, min_val=0.04, max_val=0.95)
        draw_curved_stroke(
            canvas, x0, y0, x1, y1, sag, hw, br_b[b_idx], col, None, 0.84,
            val_mod_tex=(br_v[b_idx] if br_v is not None else None), val_strength=0.072,
        )

    # Layer 2A-sun (Round 27): Luminous sunlit golden-straw / warm-ochre flat-brush gouache grass-crest dabs
    # (#DFD074, #CBB654) weaving across the upper-mid meadow AND rising taller up the right meadow bank
    # (x = 0.65..1.00, y = 0.28..0.95) behind and around Amy's dark hair!
    flt_b_m = brushes["flat"]
    flt_v_m = brushes.get("flat_val")
    rng_sc = np.random.default_rng(2605031)
    for sci in range(136):
        u_sc = -0.02 + (float(sci) + float(rng_sc.uniform(0.08, 0.92))) * (1.04 / 136.0)
        d_sc = float(rng_sc.uniform(0.03, 0.84))
        xc_s = u_sc * float(W)
        ry_s = float(_ridge_y(xc_s, W, H))
        yc_s = ry_s + 8.0 * s + d_sc * (float(H) * 0.92 - ry_s)
        ph_sc = 4.20 * u_sc + 2.40 * d_sc - 5.40 * t_wind
        wave_sc = 0.68 * math.sin(ph_sc) + 0.32 * math.sin(0.62 * 4.20 * u_sc + 0.85 * 2.40 * d_sc - 3.35 * t_wind + 0.85)
        crest_w = float(np.clip(0.48 + 0.52 * wave_sc, 0.10, 1.0))
        L_sc = (78.0 + 98.0 * d_sc) * float(rng_sc.uniform(0.80, 1.34)) * s
        hw_sc = (10.5 + 12.0 * d_sc) * float(rng_sc.uniform(0.80, 1.26)) * s
        # Sweeping grass-tuft angles harmonizing with hillside flow & wind direction
        ang_base = -64.0 + float(rng_sc.uniform(-22.0, 28.0)) if (sci % 3 != 0) else -18.0 + float(rng_sc.uniform(-12.0, 12.0))
        ang_sc = math.radians(ang_base + 5.5 * wave_sc)
        dx_sc = 0.5 * L_sc * math.cos(ang_sc)
        dy_sc = 0.5 * L_sc * math.sin(ang_sc)
        # Round 46: Richer sunlit meadow-green vs. warm golden-ochre flat-brush tapestry contrast!
        roll_c = sci % 6
        if roll_c == 0:
            c_sc = (_C_CREST_OCHRE * (1.0 - 0.62 * crest_w) + _C_CREST_STRAW * (0.62 * crest_w)).astype(np.float32)
        elif roll_c == 1:
            c_sc = (_C_MEADOW_GREEN * (1.0 - 0.55 * crest_w) + _C_MEADOW_FRESH * (0.55 * crest_w)).astype(np.float32)
        elif roll_c == 2:
            c_sc = (_C_OCHRE_MID * (1.0 - 0.55 * crest_w) + _C_CREST_OCHRE * (0.55 * crest_w)).astype(np.float32)
        elif roll_c == 3:
            c_sc = (_C_MEADOW_FRESH * (1.0 - 0.42 * crest_w) + _C_CREST_OCHRE * (0.42 * crest_w)).astype(np.float32)
        elif roll_c == 4:
            c_sc = (_C_SAGE_LO * 0.36 + _C_MEADOW_GREEN * 0.64).astype(np.float32)
        else:
            c_sc = (_C_CREST_OCHRE * (1.0 - 0.48 * crest_w) + _C_CREST_STRAW * (0.48 * crest_w)).astype(np.float32)
        use_sw = (sci % 2 == 1)
        b_arr_s = sw_b if use_sw else flt_b_m
        v_arr_s = sw_v if use_sw else flt_v_m
        bi_sc = sci % len(b_arr_s)
        draw_curved_stroke(
            canvas, xc_s - dx_sc, yc_s - dy_sc, xc_s + dx_sc + 4.5 * s * wave_sc, yc_s + dy_sc,
            float(rng_sc.uniform(-10.0, 10.0)) * s, hw_sc, b_arr_s[bi_sc], c_sc, None,
            float(rng_sc.uniform(0.50, 0.78)),
            val_mod_tex=(v_arr_s[bi_sc] if v_arr_s is not None else None), val_strength=0.064,
            capillary_rim=0.0,
        )

    # Layer 2A-right (Round 27 + 51 + 58 + Round 96 + Round 103): Richer sunlit golden-wheat & sage-olive
    # overlapping broad-brush grass clusters enriching the mid-ground meadow around Amy!
    c_r96_golden_wheat = np.array([0.882, 0.804, 0.384], dtype=np.float32)  # #E1CD62 Round 103 richer sunlit golden-wheat cluster
    c_r96_olive_ochre  = np.array([0.764, 0.702, 0.314], dtype=np.float32)  # #C3B350 warm golden-olive mid-meadow gouache cluster
    c_r103_sage_olive  = np.array([0.648, 0.678, 0.286], dtype=np.float32)  # #A5AD49 Round 103 sunlit sage-olive overlapping broad-brush cluster
    rng_rb = np.random.default_rng(2705039)
    for rbi in range(68):
        u_rb = 0.22 + (float(rbi) + float(rng_rb.uniform(0.10, 0.90))) * (0.76 / 68.0)
        d_rb_t = float(rng_rb.uniform(0.02, 0.54))
        xc_rb = u_rb * float(W)
        ry_rb = float(_ridge_y(xc_rb, W, H))
        yc_rb = ry_rb + 6.0 * s + d_rb_t * (float(H) * 0.84 - ry_rb)
        d_rb = float(np.clip((yc_rb - ry_rb) / max(float(H) - ry_rb, 1.0), 0.02, 0.98))
        ph_rb = 4.20 * u_rb + 2.40 * d_rb - 5.40 * t_wind
        wave_rb = 0.68 * math.sin(ph_rb) + 0.32 * math.sin(0.62 * 4.20 * u_rb + 0.85 * 2.40 * d_rb - 3.35 * t_wind + 0.85)
        L_rb = (86.0 + 98.0 * d_rb) * float(rng_rb.uniform(0.84, 1.32)) * s
        hw_rb = (13.5 + 12.5 * d_rb) * float(rng_rb.uniform(0.84, 1.26)) * s
        ang_rb = math.radians(-26.0 + float(rng_rb.uniform(-24.0, 14.0)) + 4.5 * wave_rb) if (rbi % 2 == 0) else math.radians(-68.0 + float(rng_rb.uniform(-16.0, 20.0)) + 5.0 * wave_rb)
        dx_rb = 0.5 * L_rb * math.cos(ang_rb)
        dy_rb = 0.5 * L_rb * math.sin(ang_rb)
        roll_rb = rbi % 4
        if roll_rb == 0:
            c_rb = c_r96_golden_wheat
        elif roll_rb == 1:
            c_rb = c_r96_olive_ochre
        elif roll_rb == 2:
            c_rb = _C_HILL_GOLD_HI.astype(np.float32)
        else:
            c_rb = (_C_CREST_STRAW * 0.58 + _C_GOLDEN_SAGE * 0.42).astype(np.float32)
        bi_rb = rbi % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_rb - dx_rb, yc_rb - dy_rb, xc_rb + dx_rb + 4.8 * s * wave_rb, yc_rb + dy_rb,
            float(rng_rb.uniform(-9.0, 9.0)) * s, hw_rb, flt_b_m[bi_rb], c_rb, None,
            float(rng_rb.uniform(0.62, 0.84)),
            val_mod_tex=(flt_v_m[bi_rb] if flt_v_m is not None else None), val_strength=0.064,
            capillary_rim=0.0,
        )

    # Round 103 additive golden-wheat & sunlit sage-olive overlapping broad-brush meadow clusters around Amy
    rng_r103 = np.random.default_rng(1030503)
    for r103i in range(16):
        u_103 = 0.16 + (float(r103i) + float(rng_r103.uniform(0.12, 0.88))) * (0.80 / 16.0)
        d_103_t = float(rng_r103.uniform(0.04, 0.60))
        xc_103 = u_103 * float(W)
        ry_103 = float(_ridge_y(xc_103, W, H))
        yc_103 = ry_103 + 7.0 * s + d_103_t * (float(H) * 0.84 - ry_103)
        d_103 = float(np.clip((yc_103 - ry_103) / max(float(H) - ry_103, 1.0), 0.02, 0.98))
        ph_103 = 4.20 * u_103 + 2.40 * d_103 - 5.40 * t_wind
        wave_103 = 0.68 * math.sin(ph_103) + 0.32 * math.sin(0.62 * 4.20 * u_103 + 0.85 * 2.40 * d_103 - 3.35 * t_wind + 0.85)
        L_103 = (82.0 + 90.0 * d_103) * float(rng_r103.uniform(0.86, 1.24)) * s
        hw_103 = (13.0 + 11.5 * d_103) * float(rng_r103.uniform(0.84, 1.22)) * s
        ang_103 = math.radians(-24.0 + float(rng_r103.uniform(-20.0, 14.0)) + 4.4 * wave_103) if (r103i % 2 == 0) else math.radians(-64.0 + float(rng_r103.uniform(-16.0, 18.0)) + 4.8 * wave_103)
        dx_103 = 0.5 * L_103 * math.cos(ang_103)
        dy_103 = 0.5 * L_103 * math.sin(ang_103)
        c_103 = c_r96_golden_wheat if (r103i % 3 == 0) else (c_r103_sage_olive if (r103i % 3 == 1) else c_r96_olive_ochre)
        bi_103 = r103i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_103 - dx_103, yc_103 - dy_103, xc_103 + dx_103 + 4.5 * s * wave_103, yc_103 + dy_103,
            float(rng_r103.uniform(-8.5, 8.5)) * s, hw_103, flt_b_m[bi_103], c_103, None,
            float(rng_r103.uniform(0.56, 0.76)),
            val_mod_tex=(flt_v_m[bi_103] if flt_v_m is not None else None), val_strength=0.062,
            capillary_rim=0.0,
        )

    # Round 142: Chunkier angled broad-brush olive-ochre (#9BA342, #C4B956) vs deep moss (#4B5724, #37421A)
    # meadow grass slabs strictly below ridge & behind Amy, locked deterministically to travelling wind wave!
    c_r142_olive  = np.array([0.608, 0.639, 0.259], dtype=np.float32)  # #9BA342 angled broad-brush olive-ochre slab
    c_r142_ochre  = np.array([0.769, 0.725, 0.337], dtype=np.float32)  # #C4B956 sunlit warm olive-ochre slab
    c_r142_moss1  = np.array([0.294, 0.341, 0.141], dtype=np.float32)  # #4B5724 deep moss meadow slab
    c_r142_moss2  = np.array([0.216, 0.259, 0.102], dtype=np.float32)  # #37421A deep moss shadow trough slab
    rng_r142 = np.random.default_rng(1420503)
    for r142i in range(28):
        u_142 = 0.04 + (float(r142i) + float(rng_r142.uniform(0.10, 0.90))) * (0.92 / 28.0)
        d_142_t = float(rng_r142.uniform(0.06, 0.78))
        xc_142 = u_142 * float(W)
        ry_142 = float(_ridge_y(xc_142, W, H))
        yc_142 = ry_142 + 12.0 * s + d_142_t * (float(H) * 0.88 - ry_142)
        d_142 = float(np.clip((yc_142 - ry_142) / max(float(H) - ry_142, 1.0), 0.04, 0.98))
        ph_142 = 4.20 * u_142 + 2.40 * d_142 - 5.40 * t_wind
        wave_142 = 0.68 * math.sin(ph_142) + 0.32 * math.sin(0.62 * 4.20 * u_142 + 0.85 * 2.40 * d_142 - 3.35 * t_wind + 0.85)
        L_142 = (86.0 + 104.0 * d_142) * float(rng_r142.uniform(0.84, 1.24)) * s
        hw_142 = (16.5 + 14.0 * d_142) * float(rng_r142.uniform(0.86, 1.22)) * s
        ang_142 = math.radians((-28.0 if (r142i % 2 == 0) else -62.0) + float(rng_r142.uniform(-14.0, 14.0)) + 4.4 * wave_142)
        dx_142 = 0.5 * L_142 * math.cos(ang_142)
        dy_142 = 0.5 * L_142 * math.sin(ang_142)
        if d_142_t < 0.36:
            c_142 = c_r142_ochre if (r142i % 2 == 0) else c_r142_olive
        elif d_142_t < 0.62:
            c_142 = c_r142_olive if (r142i % 3 != 0) else c_r142_moss1
        else:
            c_142 = c_r142_moss1 if (r142i % 2 == 0) else c_r142_moss2
        bi_142 = r142i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_142 - dx_142, yc_142 - dy_142, xc_142 + dx_142 + 4.6 * s * wave_142, yc_142 + dy_142,
            float(rng_r142.uniform(-6.5, 6.5)) * s, hw_142, flt_b_m[bi_142], c_142, None,
            float(rng_r142.uniform(0.46, 0.66)),
            val_mod_tex=(flt_v_m[bi_142] if flt_v_m is not None else None), val_strength=0.068,
            capillary_rim=0.0,
        )

    # Round 144: 3 broader warm golden-ochre / sage-olive flat-bristle meadow sweeps
    # (#B8AF5A, #8D9444, #58632B) across the open mid-meadow behind Amy, deterministically
    # locked to travelling wind wave `t_wind` (exact 0.0 hold stillness)!
    c_r144_ochre = np.array([0.722, 0.686, 0.353], dtype=np.float32)  # #B8AF5A broad warm golden-ochre meadow sweep
    c_r144_sage  = np.array([0.553, 0.580, 0.267], dtype=np.float32)  # #8D9444 broad sage-olive mid-meadow sweep
    c_r144_moss  = np.array([0.345, 0.388, 0.169], dtype=np.float32)  # #58632B broad olive-moss grounding sweep
    r144_mid_sweeps = [
        # (u0, d0, u1, d1, sag_px, hw_px, col, alp, bi)
        (0.18, 0.14, 0.58, 0.24, -10.0, 32.0, c_r144_ochre, 0.44, 0),
        (0.36, 0.30, 0.78, 0.40,  -8.5, 34.0, c_r144_sage,  0.46, 1),
        (0.24, 0.46, 0.68, 0.56,   7.5, 30.0, c_r144_moss,  0.40, 2),
    ]
    for r144_i, (u0_s, d0_s, u1_s, d1_s, sag_s, hw_s, c_s, alp_s, bi_s) in enumerate(r144_mid_sweeps):
        x0_s = u0_s * float(W)
        x1_s = u1_s * float(W)
        ry0_s = float(_ridge_y(x0_s, W, H))
        ry1_s = float(_ridge_y(x1_s, W, H))
        y0_s = ry0_s + 14.0 * s + d0_s * (float(H) * 0.78 - ry0_s)
        y1_s = ry1_s + 14.0 * s + d1_s * (float(H) * 0.78 - ry1_s)
        ph_144 = 3.80 * (0.5 * (u0_s + u1_s)) + 2.10 * (0.5 * (d0_s + d1_s)) - 5.40 * t_wind
        wv_144 = 0.68 * math.sin(ph_144) + 0.32 * math.sin(2.40 * (u0_s + u1_s) - 3.35 * t_wind + 0.6)
        b_idx_144 = bi_s % len(flt_b_m)
        draw_curved_stroke(
            canvas,
            x0_s, y0_s, x1_s + 5.5 * s * wv_144, y1_s,
            sag_s * s, hw_s * s, flt_b_m[b_idx_144], c_s, None, alp_s,
            val_mod_tex=(flt_v_m[b_idx_144] if flt_v_m is not None else None), val_strength=0.056,
            capillary_rim=0.0,
        )

    # Round 120: Soft sunlit golden-straw (#C9BC58) & warm sage-olive (#9DA446) horizontal flat-brush highlight
    # sweeps warming the mid-ground meadow ridge behind Amy's back/hair while preserving deep olive-moss roots
    # at the lower foreground (locked to `t_wind` -> exact 0.0 hold stillness)!
    c_r120_straw_ridge = np.array([0.788, 0.737, 0.345], dtype=np.float32)  # #C9BC58 sunlit golden-straw ridge sweep
    c_r120_sage_ridge  = np.array([0.532, 0.652, 0.258], dtype=np.float32)  # #9DA446-derived fresh warm sage-olive ridge sweep (G-R=0.120)
    rng_r120 = np.random.default_rng(1200503)
    for r120i in range(20):
        u_120 = 0.16 + (float(r120i) + float(rng_r120.uniform(0.12, 0.88))) * (0.78 / 20.0)
        d_120_t = float(rng_r120.uniform(0.05, 0.36))
        xc_120 = u_120 * float(W)
        ry_120 = float(_ridge_y(xc_120, W, H))
        yc_120 = ry_120 + 6.0 * s + d_120_t * (float(H) * 0.78 - ry_120)
        d_120 = float(np.clip((yc_120 - ry_120) / max(float(H) - ry_120, 1.0), 0.04, 0.76))
        ph_120 = 4.20 * u_120 + 2.40 * d_120 - 5.40 * t_wind
        wave_120 = 0.68 * math.sin(ph_120) + 0.32 * math.sin(0.62 * 4.20 * u_120 + 0.85 * 2.40 * d_120 - 3.35 * t_wind + 0.85)
        L_120 = (96.0 + 72.0 * d_120) * float(rng_r120.uniform(0.86, 1.24)) * s
        hw_120 = (11.0 + 8.5 * d_120) * float(rng_r120.uniform(0.85, 1.20)) * s
        ang_120 = math.radians(-11.0 + float(rng_r120.uniform(-9.0, 9.0)) + 3.2 * wave_120)
        dx_120 = 0.5 * L_120 * math.cos(ang_120)
        dy_120 = 0.5 * L_120 * math.sin(ang_120)
        c_120 = c_r120_straw_ridge if (r120i % 2 == 0) else c_r120_sage_ridge
        bi_120 = r120i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_120 - dx_120, yc_120 - dy_120, xc_120 + dx_120 + 4.2 * s * wave_120, yc_120 + dy_120,
            float(rng_r120.uniform(-6.5, 6.5)) * s, hw_120, flt_b_m[bi_120], c_120, None,
            float(rng_r120.uniform(0.38, 0.52)),
            val_mod_tex=(flt_v_m[bi_120] if flt_v_m is not None else None), val_strength=0.060,
            capillary_rim=0.0,
        )

    # Round 122: Warm mid-ground & upper-right meadow hill behind Amy toward sun-baked golden-wheat (#C8B654)
    # & ochre-straw (#B4A246) with soft sunlit grass-tip shimmer (strictly locked to `t_wind` -> 0.0 hold stillness!)
    c_r122_wheat_hill = np.array([0.784, 0.714, 0.329], dtype=np.float32)  # #C8B654 sun-baked golden-wheat hill sweep
    c_r122_ochre_hill = np.array([0.706, 0.635, 0.275], dtype=np.float32)  # #B4A246 sun-baked ochre-straw hill sweep
    c_r122_sage_acc   = np.array([0.502, 0.626, 0.242], dtype=np.float32)  # fresh sunlit meadow-sage accent preserving green-gold contrast (G-R=0.124)
    c_r122_tip_shimmer = np.array([0.847, 0.784, 0.408], dtype=np.float32) # #D8C868 soft sunlit grass-tip shimmer
    rng_r122 = np.random.default_rng(1220503)
    for r122i in range(16):
        u_122 = 0.24 + (float(r122i) + float(rng_r122.uniform(0.12, 0.88))) * (0.70 / 16.0)
        d_122_t = float(rng_r122.uniform(0.03, 0.34))
        xc_122 = u_122 * float(W)
        ry_122 = float(_ridge_y(xc_122, W, H))
        yc_122 = ry_122 + 5.0 * s + d_122_t * (float(H) * 0.72 - ry_122)
        d_122 = float(np.clip((yc_122 - ry_122) / max(float(H) - ry_122, 1.0), 0.04, 0.72))
        ph_122 = 4.20 * u_122 + 2.40 * d_122 - 5.40 * t_wind
        wave_122 = 0.68 * math.sin(ph_122) + 0.32 * math.sin(0.62 * 4.20 * u_122 + 0.85 * 2.40 * d_122 - 3.35 * t_wind + 0.85)
        L_122 = (86.0 + 64.0 * d_122) * float(rng_r122.uniform(0.86, 1.22)) * s
        hw_122 = (10.0 + 7.5 * d_122) * float(rng_r122.uniform(0.85, 1.18)) * s
        ang_122 = math.radians(-11.0 + float(rng_r122.uniform(-8.0, 8.0)) + 3.0 * wave_122)
        dx_122 = 0.5 * L_122 * math.cos(ang_122)
        dy_122 = 0.5 * L_122 * math.sin(ang_122)
        c_122 = c_r122_sage_acc if (r122i % 4 == 3) else (c_r122_wheat_hill if (r122i % 2 == 0) else c_r122_ochre_hill)
        bi_122 = r122i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_122 - dx_122, yc_122 - dy_122, xc_122 + dx_122 + 4.0 * s * wave_122, yc_122 + dy_122,
            float(rng_r122.uniform(-6.0, 6.0)) * s, hw_122, flt_b_m[bi_122], c_122, None,
            float(rng_r122.uniform(0.30, 0.42)),
            val_mod_tex=(flt_v_m[bi_122] if flt_v_m is not None else None), val_strength=0.056,
            capillary_rim=0.0,
        )
    # Soft sunlit grass-tip shimmer dabs along the upper-right hill behind Amy
    for sh_i in range(10):
        u_sh = 0.52 + (float(sh_i) + float(rng_r122.uniform(0.15, 0.85))) * (0.42 / 10.0)
        d_sh_t = float(rng_r122.uniform(0.03, 0.24))
        xc_sh = u_sh * float(W)
        ry_sh = float(_ridge_y(xc_sh, W, H))
        yc_sh = ry_sh + 4.0 * s + d_sh_t * (float(H) * 0.68 - ry_sh)
        ph_sh = 4.20 * u_sh + 2.40 * d_sh_t - 5.40 * t_wind
        wave_sh = 0.68 * math.sin(ph_sh) + 0.32 * math.sin(0.62 * 4.20 * u_sh + 0.85 * 2.40 * d_sh_t - 3.35 * t_wind + 0.85)
        L_sh = float(rng_r122.uniform(38.0, 66.0)) * s
        hw_sh = float(rng_r122.uniform(5.2, 8.6)) * s
        ang_sh = math.radians(-16.0 + float(rng_r122.uniform(-10.0, 8.0)) + 2.8 * wave_sh)
        dx_sh = 0.5 * L_sh * math.cos(ang_sh)
        dy_sh = 0.5 * L_sh * math.sin(ang_sh)
        bi_sh = sh_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_sh - dx_sh, yc_sh - dy_sh, xc_sh + dx_sh + 3.2 * s * wave_sh, yc_sh + dy_sh,
            float(rng_r122.uniform(-4.5, 4.5)) * s, hw_sh, flt_b_m[bi_sh], c_r122_tip_shimmer, None,
            float(rng_r122.uniform(0.28, 0.40)),
            val_mod_tex=(flt_v_m[bi_sh] if flt_v_m is not None else None), val_strength=0.048,
            capillary_rim=0.0,
        )

    # Round 111: Gently arching sunlit warm-ochre / olive broad flat-brush bands across the mid-ground meadow
    # behind Amy (strictly locked to `t_wind` -> 0.0 hold drift, painted BEFORE Amy so her face/dress stay spotless!)
    rng_r111_mg = np.random.default_rng(1110503)
    c_r111_mg_ochre = np.array([0.742, 0.684, 0.308], dtype=np.float32)  # #BDAE4F sunlit warm-ochre sweeping mid-ground band
    c_r111_mg_olive = np.array([0.542, 0.568, 0.236], dtype=np.float32)  # #8A913C sunlit warm-olive sweeping mid-ground band
    for mg_i in range(14):
        u_mg = 0.08 + (float(mg_i) + float(rng_r111_mg.uniform(0.12, 0.88))) * (0.86 / 14.0)
        d_mg_t = float(rng_r111_mg.uniform(0.14, 0.52))
        xc_mg = u_mg * float(W)
        ry_mg = float(_ridge_y(xc_mg, W, H))
        yc_mg = ry_mg + 12.0 * s + d_mg_t * (float(H) * 0.74 - ry_mg)
        ph_mg = 4.20 * u_mg + 2.40 * d_mg_t - 5.40 * t_wind
        wave_mg = 0.68 * math.sin(ph_mg) + 0.32 * math.sin(0.62 * 4.20 * u_mg + 0.85 * 2.40 * d_mg_t - 3.35 * t_wind + 0.85)
        L_mg = float(rng_r111_mg.uniform(118.0, 198.0)) * s
        hw_mg = float(rng_r111_mg.uniform(14.0, 22.0)) * s
        ang_mg = math.radians(-11.0 + float(rng_r111_mg.uniform(-8.0, 6.0)) + 3.0 * wave_mg)
        dx_mg = 0.5 * L_mg * math.cos(ang_mg)
        dy_mg = 0.5 * L_mg * math.sin(ang_mg)
        c_mg = c_r111_mg_ochre if (mg_i % 2 == 0) else c_r111_mg_olive
        bi_mg = mg_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_mg - dx_mg, yc_mg - dy_mg, xc_mg + dx_mg + 4.0 * s * wave_mg, yc_mg + dy_mg,
            float(rng_r111_mg.uniform(-11.0, -5.0)) * s, hw_mg, flt_b_m[bi_mg], c_mg, None,
            float(rng_r111_mg.uniform(0.46, 0.64)),
            val_mod_tex=(flt_v_m[bi_mg] if flt_v_m is not None else None), val_strength=0.056,
            capillary_rim=0.0,
        )

    # Round 170: Subtle broad-brush golden-ochre (#D2C252) & warm sunlit olive-gold (#B9B048) sunlight dabs
    # woven across the mid-ground grass slopes behind Amy (painted strictly BEFORE Amy so her face/cheek/neck
    # and white linen dress stay 100% unobstructed, locked strictly to `t_wind` -> exact 0.0 hold stillness!)
    rng_r170_mg = np.random.default_rng(17005031)
    c_r170_mg_ochre = np.array([0.824, 0.761, 0.322], dtype=np.float32)  # #D2C252 sunlit golden-ochre midground dab
    c_r170_mg_olive = np.array([0.725, 0.690, 0.282], dtype=np.float32)  # #B9B048 warm olive-gold midground dab
    for mg170_i in range(16):
        u_170 = 0.08 + (float(mg170_i) + float(rng_r170_mg.uniform(0.12, 0.88))) * (0.84 / 16.0)
        d_170_t = float(rng_r170_mg.uniform(0.08, 0.44))
        xc_170 = u_170 * float(W)
        ry_170 = float(_ridge_y(xc_170, W, H))
        yc_170 = ry_170 + 10.0 * s + d_170_t * (float(H) * 0.70 - ry_170)
        ph_170 = 4.20 * u_170 + 2.40 * d_170_t - 5.40 * t_wind
        wave_170 = 0.68 * math.sin(ph_170) + 0.32 * math.sin(0.62 * 4.20 * u_170 + 0.85 * 2.40 * d_170_t - 3.35 * t_wind + 0.85)
        L_170 = float(rng_r170_mg.uniform(68.0, 134.0)) * s
        hw_170 = float(rng_r170_mg.uniform(11.0, 19.0)) * s
        ang_170 = math.radians(-12.0 + float(rng_r170_mg.uniform(-10.0, 8.0)) + 2.8 * wave_170)
        dx_170 = 0.5 * L_170 * math.cos(ang_170)
        dy_170 = 0.5 * L_170 * math.sin(ang_170)
        c_170_mg = c_r170_mg_ochre if (mg170_i % 2 == 0) else c_r170_mg_olive
        bi_170 = mg170_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_170 - dx_170, yc_170 - dy_170, xc_170 + dx_170 + 3.4 * s * wave_170, yc_170 + dy_170,
            float(rng_r170_mg.uniform(-7.5, -2.5)) * s, hw_170, flt_b_m[bi_170], c_170_mg, None,
            float(rng_r170_mg.uniform(0.24, 0.36)),
            val_mod_tex=(flt_v_m[bi_170] if flt_v_m is not None else None), val_strength=0.052,
            capillary_rim=0.0,
        )

    # Round 174: 10 fuller sunlit golden-olive (#9EA544 / #B6B856) broad-brush grass plumes enriching
    # the upper-right meadow slope behind Amy's dark hair (x in [0.70, 0.98], y in [0.34, 0.62], painted
    # strictly BEFORE Amy so her face/cheek & white dress stay 100% unobstructed, locked to t_wind -> 0.0 hold!)
    rng_r174_ur = np.random.default_rng(17405031)
    c_r174_ur_olive = np.array([0.620, 0.647, 0.267], dtype=np.float32)  # #9EA544 sunlit golden-olive upper-right plume
    c_r174_ur_gold  = np.array([0.714, 0.722, 0.337], dtype=np.float32)  # #B6B856 bright golden-olive upper-right plume
    for ur174_i in range(10):
        u_174 = 0.71 + (float(ur174_i) + float(rng_r174_ur.uniform(0.14, 0.86))) * (0.26 / 10.0)
        v_174 = float(rng_r174_ur.uniform(0.36, 0.60))
        xc_174 = u_174 * float(W)
        yc_174 = v_174 * float(H)
        ph_174 = 4.20 * u_174 + 2.40 * v_174 - 5.40 * t_wind
        wave_174 = 0.68 * math.sin(ph_174) + 0.32 * math.sin(0.62 * 4.20 * u_174 + 0.85 * 2.40 * v_174 - 3.35 * t_wind + 0.85)
        L_174 = float(rng_r174_ur.uniform(76.0, 142.0)) * s
        hw_174 = float(rng_r174_ur.uniform(13.0, 22.0)) * s
        ang_174 = math.radians(-18.0 + float(rng_r174_ur.uniform(-12.0, 10.0)) + 2.8 * wave_174)
        dx_174 = 0.5 * L_174 * math.cos(ang_174)
        dy_174 = 0.5 * L_174 * math.sin(ang_174)
        c_174_ur = c_r174_ur_gold if (ur174_i % 2 == 0) else c_r174_ur_olive
        bi_174 = ur174_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_174 - dx_174, yc_174 - dy_174, xc_174 + dx_174 + 3.2 * s * wave_174, yc_174 + dy_174,
            float(rng_r174_ur.uniform(-8.5, -3.0)) * s, hw_174, flt_b_m[bi_174], c_174_ur, None,
            float(rng_r174_ur.uniform(0.28, 0.42)),
            val_mod_tex=(flt_v_m[bi_174] if flt_v_m is not None else None), val_strength=0.052,
            capillary_rim=0.0,
        )

    # Round 178: 7 subtle warmer sunlit golden-wheat (#D8C85E / #C4B64E) diagonal breeze-swept grass highlights
    # across the midground meadow slope behind Amy's white dress (x in [0.18, 0.56], y in [0.46, 0.68], painted
    # strictly BEFORE Amy so her face/cheek, dark hair, and white linen dress stay 100% clear, locked to t_wind -> 0.0 hold!)
    rng_r178_mg = np.random.default_rng(17805031)
    c_r178_wheat_hi = np.array([0.847, 0.784, 0.369], dtype=np.float32)  # #D8C85E warmer sunlit golden-wheat highlight
    c_r178_wheat_md = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E sunlit golden-wheat breeze stroke
    for mg178_i in range(7):
        u_178 = 0.19 + (float(mg178_i) + float(rng_r178_mg.uniform(0.14, 0.86))) * (0.36 / 7.0)
        v_178 = float(rng_r178_mg.uniform(0.47, 0.66))
        xc_178 = u_178 * float(W)
        yc_178 = v_178 * float(H)
        ph_178 = 4.20 * u_178 + 2.40 * v_178 - 5.40 * t_wind
        wave_178 = 0.68 * math.sin(ph_178) + 0.32 * math.sin(0.62 * 4.20 * u_178 + 0.85 * 2.40 * v_178 - 3.35 * t_wind + 0.85)
        L_178 = float(rng_r178_mg.uniform(62.0, 118.0)) * s
        hw_178 = float(rng_r178_mg.uniform(10.0, 17.5)) * s
        ang_178 = math.radians(-16.0 + float(rng_r178_mg.uniform(-10.0, 8.0)) + 2.6 * wave_178)
        dx_178 = 0.5 * L_178 * math.cos(ang_178)
        dy_178 = 0.5 * L_178 * math.sin(ang_178)
        c_178_mg = c_r178_wheat_hi if (mg178_i % 2 == 0) else c_r178_wheat_md
        bi_178 = mg178_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_178 - dx_178, yc_178 - dy_178, xc_178 + dx_178 + 3.0 * s * wave_178, yc_178 + dy_178,
            float(rng_r178_mg.uniform(-7.0, -2.5)) * s, hw_178, flt_b_m[bi_178], c_178_mg, None,
            float(rng_r178_mg.uniform(0.22, 0.32)),
            val_mod_tex=(flt_v_m[bi_178] if flt_v_m is not None else None), val_strength=0.050,
            capillary_rim=0.0,
        )

    # Round 184: 6 broader warm olive-ochre (#C4B64E) & sunlit sage (#8E9A3E) horizontal-diagonal flat-brush
    # gouache grass-wave dabs across the mid-upper sunlit meadow ridge (x in [0.16, 0.72], y in [0.34, 0.56],
    # painted strictly BEFORE Amy so her dress, face, and hair masks stay 100% clear, on-2s wind-locked!)
    rng_r184_rg = np.random.default_rng(18405031)
    c_r184_olive_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre grass-wave dab
    c_r184_sunlit_sage = np.array([0.557, 0.604, 0.243], dtype=np.float32)  # #8E9A3E sunlit sage grass-wave dab
    for rg184_i in range(6):
        u_184 = 0.18 + (float(rg184_i) + float(rng_r184_rg.uniform(0.12, 0.86))) * (0.52 / 6.0)
        xc_184 = u_184 * float(W)
        ry_184 = float(_ridge_y(xc_184, W, H))
        v_184 = float(np.clip(max(ry_184 / float(H) + 0.012, float(rng_r184_rg.uniform(0.35, 0.55))), 0.34, 0.56))
        yc_184 = v_184 * float(H)
        ph_184 = 4.20 * u_184 + 2.40 * v_184 - 5.40 * t_wind
        wave_184 = 0.68 * math.sin(ph_184) + 0.32 * math.sin(0.62 * 4.20 * u_184 + 0.85 * 2.40 * v_184 - 3.35 * t_wind + 0.85)
        L_184 = float(rng_r184_rg.uniform(74.0, 128.0)) * s
        hw_184 = float(rng_r184_rg.uniform(12.0, 20.0)) * s
        ang_184 = math.radians(-12.0 + float(rng_r184_rg.uniform(-9.0, 7.0)) + 2.4 * wave_184)
        dx_184 = 0.5 * L_184 * math.cos(ang_184)
        dy_184 = 0.5 * L_184 * math.sin(ang_184)
        c_184_rg = c_r184_olive_ochre if (rg184_i % 2 == 0) else c_r184_sunlit_sage
        bi_184 = rg184_i % len(flt_b_m)
        draw_curved_stroke(
            canvas, xc_184 - dx_184, yc_184 - dy_184, xc_184 + dx_184 + 3.0 * s * wave_184, yc_184 + dy_184,
            float(rng_r184_rg.uniform(-6.5, -2.0)) * s, hw_184, flt_b_m[bi_184], c_184_rg, None,
            float(rng_r184_rg.uniform(0.22, 0.30)),
            val_mod_tex=(flt_v_m[bi_184] if flt_v_m is not None else None), val_strength=0.052,
            capillary_rim=0.0,
        )

    # Layer 2A-cradle (Round 51 + Round 83): Velvety deep olive-moss shadow cradle strokes (#495824 / #3E4E22)
    # and rich golden-olive (#7E8232) mid-meadow depth troughs behind Amy's white dress & dark hair!
    rng_cr = np.random.default_rng(5105031)
    c_r83_moss_trough = np.array([0.286, 0.345, 0.141], dtype=np.float32)  # #495824 deeper olive-moss trough
    c_r83_gold_olive_m = np.array([0.494, 0.510, 0.196], dtype=np.float32) # #7E8232 richer golden-olive mid-meadow
    for cri in range(44):
        # Concentrate around dress cradle (u=0.14..0.54), dark hair cradle (u=0.70..0.96), and mid-meadow troughs behind Amy
        if cri < 20:
            u_cr = 0.14 + (float(cri) + float(rng_cr.uniform(0.10, 0.90))) * (0.40 / 20.0)
            v_cr = float(rng_cr.uniform(0.68, 0.94))
        elif cri < 32:
            u_cr = 0.70 + (float(cri - 20) + float(rng_cr.uniform(0.10, 0.90))) * (0.28 / 12.0)
            v_cr = float(rng_cr.uniform(0.64, 0.92))
        else:
            u_cr = 0.16 + (float(cri - 32) + float(rng_cr.uniform(0.10, 0.90))) * (0.76 / 12.0)
            v_cr = float(rng_cr.uniform(0.48, 0.68))
        xc_cr = u_cr * float(W)
        yc_cr = v_cr * float(H)
        ph_cr = 4.20 * u_cr + 2.40 * v_cr - 5.40 * t_wind
        wave_cr = 0.68 * math.sin(ph_cr) + 0.32 * math.sin(0.62 * 4.20 * u_cr + 0.85 * 2.40 * v_cr - 3.35 * t_wind + 0.85)
        L_cr = float(rng_cr.uniform(96.0, 172.0)) * s
        hw_cr = float(rng_cr.uniform(16.0, 28.0)) * s
        ang_cr = math.radians(-16.0 + float(rng_cr.uniform(-14.0, 14.0)) + 3.5 * wave_cr)
        dx_cr = 0.5 * L_cr * math.cos(ang_cr)
        dy_cr = 0.5 * L_cr * math.sin(ang_cr)
        if cri >= 32:
            c_cr = c_r83_moss_trough if (cri % 2 == 0) else c_r83_gold_olive_m
        elif cri >= 20:
            # Round 101: Lighten/warm the shadow band directly behind Amy's dark hair bob into airy sunlit golden-ochre & warm-olive grass depth
            c_r101_hair_ochre = np.array([0.722, 0.659, 0.298], dtype=np.float32)  # #B8A84C airy sunlit golden-ochre grass
            c_r101_hair_olive = np.array([0.494, 0.518, 0.212], dtype=np.float32)  # #7E8436 warm-olive grass depth
            c_cr = c_r101_hair_ochre if (cri % 2 == 0) else c_r101_hair_olive
        else:
            c_cr = _C_CRADLE_MOSS_DEEP if (cri % 2 == 0) else c_r83_moss_trough
        bi_cr = cri % len(br_b)
        draw_curved_stroke(
            canvas, xc_cr - dx_cr, yc_cr - dy_cr, xc_cr + dx_cr + 4.0 * s * wave_cr, yc_cr + dy_cr,
            float(rng_cr.uniform(-8.0, 8.0)) * s, hw_cr, br_b[bi_cr], c_cr, None,
            float(rng_cr.uniform(0.60, 0.82)),
            val_mod_tex=(br_v[bi_cr] if br_v is not None else None), val_strength=0.058,
            capillary_rim=0.0,
        )

    # Layer 2B-1 (Tier 1): Horizon-crest & upper-meadow textured gouache grass silhouettes (organic undulating crest!)
    for (_, x0, y0, d_h, L_h, w_h, ang_h, droop_h, stiff_h, tone_h, seed_h) in horizon_blades:
        pose_h = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x0, y_root=y0, depth=d_h, length=L_h,
            base_angle_rad=ang_h, rest_droop_rad=droop_h * 0.72,
            t_sec=t_wind, n_segments=5, stiffness=stiff_h,
            gust_settle=gust_settle, width_base=w_h * 1.15, blade_seed=seed_h,
            x_span=float(W), wind_amp=0.25,
        )
        sun_l = float(np.clip(0.38 + 0.48 * tone_h + 0.10 * pose_h["wind_load"], 0.16, 0.90))
        _draw_cantilever_ribbon_blade(
            canvas, pose_h,
            c_root=_C_SAGE_LO,
            c_under=_C_MOSS_MID,
            c_mid=_C_SAGE_HI * (1.0 - tone_h) + _C_OCHRE_MID * tone_h,
            c_sun=_C_SUN_LO * 0.45 + _C_SUN_HI * 0.55,
            c_edge=_C_SUN_EDGE,
            alpha=0.86, blade_seed=seed_h,
            sun_boost=sun_l, edge_strength=0.22,
            haze_k=0.12, sky_hor=sky_hor,
            plane_bias=0.14 if tone_h > 0.55 else -0.14,
        )

    # Layer 2B-1b (Round 69 + Round 70 + Round 92): Lush, wind-swaying tall horizon-breaking curved grass blades &
    # golden-ochre feathery seed-head stalks spanning left, airy mid-frame horizon crest (u in 0.28..0.68), and
    # fuller/taller right horizon ridges so the meadow silhouette blends organically into the pale cerulean horizon sky!
    rng_hb = np.random.default_rng(6905031)
    hb_zones = (
        (0.01, 0.34, 24),   # Left horizon ridge reed & seed-head bank
        (0.56, 0.99, 44),   # Round 70: Fuller right horizon ridge reed & seed-head bank (behind Amy's upper torso & hair)
        (0.27, 0.66, 26),   # Round 92: Airy, varied-angle mid-frame sunlit golden-olive & warm-sage horizon grass tips
    )
    hb_idx = 0
    for u_lo_hb, u_hi_hb, n_hb in hb_zones:
        for ki in range(n_hb):
            hb_idx += 1
            u_hb = u_lo_hb + (float(ki) + float(rng_hb.uniform(0.12, 0.88))) * ((u_hi_hb - u_lo_hb) / float(n_hb))
            x_hb = u_hb * float(W)
            ry_hb = float(_ridge_y(x_hb, W, H))
            y_hb = ry_hb + float(rng_hb.uniform(6.0, 26.0)) * s
            is_seed_stalk = (ki % 3 == 0)
            counter_hb = (float(rng_hb.random()) < 0.28)
            lean_hb = math.radians(float(rng_hb.uniform(-24.0, -7.0)) if counter_hb else float(rng_hb.uniform(10.0, 34.0)))
            droop_hb = math.radians(float(rng_hb.uniform(-42.0, -18.0)) if counter_hb else float(rng_hb.uniform(22.0, 52.0)))
            right_tall_boost = 1.26 if (u_hb >= 0.62) else 1.0
            right_wid_boost = 1.14 if (u_hb >= 0.62) else 1.0
            len_hb = float(rng_hb.uniform(74.0, 128.0) if is_seed_stalk else rng_hb.uniform(54.0, 108.0)) * right_tall_boost * s
            wid_hb = float(rng_hb.uniform(2.6, 4.0) if is_seed_stalk else rng_hb.uniform(4.2, 7.6)) * right_wid_boost * s
            pose_hb = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x_hb, y_root=y_hb, depth=0.14 + float(rng_hb.uniform(0.0, 0.14)), length=len_hb,
                base_angle_rad=-0.5 * math.pi + lean_hb, rest_droop_rad=droop_hb * 0.70,
                t_sec=t_wind, n_segments=7, stiffness=float(rng_hb.uniform(0.76, 1.12)),
                gust_settle=gust_settle, width_base=wid_hb, blade_seed=69.0 + float(hb_idx) * 1.43,
                x_span=float(W), wind_amp=0.26,
            )
            _draw_cantilever_ribbon_blade(
                canvas, pose_hb,
                c_root=_C_MOSS_MID,
                c_under=_C_SAGE_LO,
                c_mid=_C_GOLDEN_SAGE if is_seed_stalk else (_C_SAGE_HI * 0.50 + _C_OCHRE_MID * 0.50),
                c_sun=_C_WHEAT_GOLD_GLINT if is_seed_stalk else _C_SUN_HI,
                c_edge=_C_WHEAT_TIP_HI if is_seed_stalk else _C_SUN_EDGE,
                alpha=0.88 if is_seed_stalk else 0.90,
                blade_seed=69.0 + float(hb_idx) * 1.43,
                sun_boost=0.84 if is_seed_stalk else 0.72,
                edge_strength=0.44 if is_seed_stalk else 0.34,
                haze_k=0.06, sky_hor=sky_hor,
                plane_bias=0.22 if (hb_idx % 2 == 0) else -0.14,
            )
            if is_seed_stalk:
                _draw_wispy_seed_head(canvas, pose_hb, s, draw_stamp, fp_b, blade_seed=69.0 + float(hb_idx) * 1.43)

    # Round 164: Soft organic olive-ochre grass-tip horizon feathering across the grass-to-sky ridge
    # (gentle airy tips locked strictly to t_wind -> exact 0.0 hold stillness, open zenith sky 100% clear!)
    c_r164_hor_root  = np.array([0.369, 0.424, 0.165], dtype=np.float32)  # #5E6C2A soft horizon olive-moss base
    c_r164_hor_mid   = np.array([0.620, 0.635, 0.259], dtype=np.float32)  # #9EA242 organic olive-ochre horizon grass tip
    c_r164_hor_sun   = np.array([0.816, 0.769, 0.345], dtype=np.float32)  # #D0C458 sunlit warm-ochre horizon feather
    c_r164_hor_edge  = np.array([0.878, 0.835, 0.431], dtype=np.float32)  # #E0D56E pale golden-ochre tip catchlight
    rng_r164_hor = np.random.default_rng(1640503)
    for hi164 in range(16):
        u_h164 = 0.03 + (float(hi164) + float(rng_r164_hor.uniform(0.15, 0.85))) * (0.93 / 16.0)
        x_h164 = u_h164 * float(W)
        y_h164 = float(_ridge_y(x_h164, W, H)) + float(rng_r164_hor.uniform(5.0, 18.0)) * s
        lean_h164 = math.radians(float(rng_r164_hor.uniform(-16.0, 26.0)))
        droop_h164 = math.radians(float(rng_r164_hor.uniform(-24.0, 38.0)))
        len_h164 = float(rng_r164_hor.uniform(34.0, 62.0)) * s
        wid_h164 = float(rng_r164_hor.uniform(3.8, 6.2)) * s
        pose_h164 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x_h164, y_root=y_h164, depth=0.18 + float(rng_r164_hor.uniform(0.0, 0.10)), length=len_h164,
            base_angle_rad=-0.5 * math.pi + lean_h164, rest_droop_rad=droop_h164 * 0.68,
            t_sec=t_wind, n_segments=6, stiffness=float(rng_r164_hor.uniform(0.80, 1.08)),
            gust_settle=gust_settle, width_base=wid_h164, blade_seed=164.0 + float(hi164) * 1.37,
            x_span=float(W), wind_amp=0.25,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_h164,
            c_root=c_r164_hor_root,
            c_under=c_r164_hor_root,
            c_mid=c_r164_hor_mid,
            c_sun=c_r164_hor_sun,
            c_edge=c_r164_hor_edge,
            alpha=0.76, blade_seed=164.0 + float(hi164) * 1.37,
            sun_boost=0.74, edge_strength=0.38,
            haze_k=0.14, sky_hor=sky_hor,
            plane_bias=0.16 if (hi164 % 2 == 0) else -0.10,
        )

    # Round 170: Varied-height organic golden-olive grass tufts & delicate wispy seed-head tips along the
    # upper-left (8 tufts) and upper-right (10 tufts) meadow crest rising organically into the lower horizon sky
    # to break up skyline uniformity (locked strictly to `t_wind` -> exact 0.0 hold stillness!)
    c_r170_crest_root = np.array([0.341, 0.400, 0.149], dtype=np.float32)  # #576626 organic crest olive-moss base
    c_r170_crest_mid  = np.array([0.604, 0.627, 0.247], dtype=np.float32)  # #9AA03F varied-height golden-olive tuft body
    c_r170_crest_sun  = np.array([0.800, 0.745, 0.322], dtype=np.float32)  # #CCBE52 sunlit golden-ochre crest tuft
    c_r170_crest_tip  = np.array([0.890, 0.843, 0.431], dtype=np.float32)  # #E3D76E airy sunlit golden-straw tip catchlight
    rng_r170_crest = np.random.default_rng(17005032)
    r170_crest_banks = [
        (0.02, 0.36, 8),   # Upper-left meadow crest bank
        (0.58, 0.98, 10),  # Upper-right meadow crest bank
    ]
    r170_ci = 0
    for u0_170, u1_170, n_170 in r170_crest_banks:
        for bi170 in range(n_170):
            u_c170 = u0_170 + (float(bi170) + float(rng_r170_crest.uniform(0.12, 0.88))) * ((u1_170 - u0_170) / float(n_170))
            x_c170 = u_c170 * float(W)
            y_c170 = float(_ridge_y(x_c170, W, H)) + float(rng_r170_crest.uniform(4.0, 16.0)) * s
            is_seed_170 = (bi170 % 2 == 0)
            lean_c170 = math.radians(float(rng_r170_crest.uniform(-18.0, 28.0)))
            droop_c170 = math.radians(float(rng_r170_crest.uniform(-26.0, 42.0)))
            len_c170 = float(rng_r170_crest.uniform(58.0, 92.0) if is_seed_170 else rng_r170_crest.uniform(42.0, 74.0)) * s
            wid_c170 = float(rng_r170_crest.uniform(3.4, 5.6)) * s
            pose_c170 = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x_c170, y_root=y_c170, depth=0.16 + float(rng_r170_crest.uniform(0.0, 0.12)), length=len_c170,
                base_angle_rad=-0.5 * math.pi + lean_c170, rest_droop_rad=droop_c170 * 0.70,
                t_sec=t_wind, n_segments=7, stiffness=float(rng_r170_crest.uniform(0.76, 1.06)),
                gust_settle=gust_settle, width_base=wid_c170, blade_seed=170.0 + float(r170_ci) * 1.49,
                x_span=float(W), wind_amp=0.26,
            )
            _draw_cantilever_ribbon_blade(
                canvas, pose_c170,
                c_root=c_r170_crest_root,
                c_under=c_r170_crest_root,
                c_mid=c_r170_crest_mid,
                c_sun=c_r170_crest_sun,
                c_edge=c_r170_crest_tip,
                alpha=0.82 if is_seed_170 else 0.78,
                blade_seed=170.0 + float(r170_ci) * 1.49,
                sun_boost=0.80 if is_seed_170 else 0.72,
                edge_strength=0.42 if is_seed_170 else 0.36,
                haze_k=0.12, sky_hor=sky_hor,
                plane_bias=0.18 if (r170_ci % 2 == 0) else -0.10,
            )
            if is_seed_170:
                _draw_wispy_seed_head(canvas, pose_c170, s, draw_stamp, fp_b, blade_seed=170.0 + float(r170_ci) * 1.49)
            r170_ci += 1

    # Layer 2B-1c (Round 136): Taller, airier golden-olive arching grass blades woven into the far-right midground
    # strictly behind Amy's dark hair (painted BEFORE _paint_amy_placeholder so her sunlit face/cheek stay 100%
    # unobstructed and locked strictly to `t_wind` -> exact 0.0 hold stillness on 132 == 133!)
    c_r136_fr_root = np.array([0.333, 0.388, 0.149], dtype=np.float32)  # #556326 warm olive-moss blade root
    c_r136_fr_mid  = np.array([0.698, 0.675, 0.290], dtype=np.float32)  # #B2AC4A airy golden-olive arching blade mid
    c_r136_fr_sun  = np.array([0.784, 0.745, 0.353], dtype=np.float32)  # #C8BE5A sunlit golden-olive arching crest
    c_r136_fr_tip  = np.array([0.878, 0.831, 0.447], dtype=np.float32)  # #E0D472 airy golden-straw tip glint
    rng_r136_fr = np.random.default_rng(1360503)
    for fri in range(14):
        u_fr = 0.75 + (float(fri) + float(rng_r136_fr.uniform(0.10, 0.90))) * (0.24 / 14.0)
        x_fr = u_fr * float(W)
        ry_fr = float(_ridge_y(x_fr, W, H))
        y_fr = ry_fr + float(rng_r136_fr.uniform(24.0, 148.0)) * s
        counter_fr = (fri % 3 == 0)
        lean_fr = math.radians(float(rng_r136_fr.uniform(-22.0, -8.0)) if counter_fr else float(rng_r136_fr.uniform(10.0, 28.0)))
        droop_fr = math.radians(float(rng_r136_fr.uniform(-54.0, -28.0)) if counter_fr else float(rng_r136_fr.uniform(28.0, 58.0)))
        len_fr = float(rng_r136_fr.uniform(118.0, 188.0)) * s
        wid_fr = float(rng_r136_fr.uniform(3.8, 6.8)) * s
        pose_fr = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x_fr, y_root=y_fr, depth=0.34 + float(rng_r136_fr.uniform(0.0, 0.20)), length=len_fr,
            base_angle_rad=-0.5 * math.pi + lean_fr, rest_droop_rad=droop_fr * 0.76,
            t_sec=t_wind, n_segments=7, stiffness=float(rng_r136_fr.uniform(0.74, 1.06)),
            gust_settle=gust_settle, width_base=wid_fr, blade_seed=136.0 + float(fri) * 2.17,
            x_span=float(W), wind_amp=0.28,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_fr,
            c_root=c_r136_fr_root,
            c_under=_C_SAGE_LO,
            c_mid=c_r136_fr_mid,
            c_sun=c_r136_fr_sun,
            c_edge=c_r136_fr_tip,
            alpha=0.82,
            blade_seed=136.0 + float(fri) * 2.17,
            sun_boost=0.80,
            edge_strength=0.40,
            haze_k=0.05, sky_hor=sky_hor,
            plane_bias=0.20 if (fri % 2 == 0) else -0.12,
        )

    # Layer 2B-1d (Round 166): Warmer golden-ochre (#C6B64B / #D6C65A) & olive-sage (#768036 / #8A923E) sunlit tuft
    # variation in the midground meadow behind Amy's white dress (painted BEFORE _paint_amy_placeholder so her face
    # and dress stay 100% unobstructed, locked strictly to `t_wind` -> exact 0.0 hold stillness!)
    c_r166_mg_root  = np.array([0.255, 0.357, 0.125], dtype=np.float32)  # #415B20 midground olive-moss tuft root (G-R=0.102)
    c_r166_mg_sage  = np.array([0.400, 0.530, 0.196], dtype=np.float32)  # #668732 fresh olive-sage midground tuft (G-R=0.130)
    c_r166_mg_olive = np.array([0.468, 0.596, 0.228], dtype=np.float32)  # #77983A sunlit olive-sage midground body (G-R=0.128)
    c_r166_mg_ochre = np.array([0.776, 0.714, 0.294], dtype=np.float32)  # #C6B64B warm golden-ochre midground tuft
    c_r166_mg_sun   = np.array([0.839, 0.776, 0.353], dtype=np.float32)  # #D6C65A sunlit golden-ochre catchlight
    rng_r166_mg = np.random.default_rng(1660503)
    for mgi166 in range(18):
        u_mg = 0.16 + (float(mgi166) + float(rng_r166_mg.uniform(0.12, 0.88))) * (0.56 / 18.0)
        x_mg = u_mg * float(W)
        ry_mg = float(_ridge_y(x_mg, W, H))
        y_mg = ry_mg + float(rng_r166_mg.uniform(26.0, 146.0)) * s
        is_ochre_mg = (mgi166 % 2 == 0)
        lean_mg = math.radians(float(rng_r166_mg.uniform(-18.0, 28.0)))
        droop_mg = math.radians(float(rng_r166_mg.uniform(-34.0, 46.0)))
        len_mg = float(rng_r166_mg.uniform(68.0, 128.0)) * s
        wid_mg = float(rng_r166_mg.uniform(7.2, 12.6)) * s
        pose_mg166 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x_mg, y_root=y_mg, depth=0.30 + float(rng_r166_mg.uniform(0.0, 0.18)), length=len_mg,
            base_angle_rad=-0.5 * math.pi + lean_mg, rest_droop_rad=droop_mg * 0.70,
            t_sec=t_wind, n_segments=7, stiffness=float(rng_r166_mg.uniform(0.78, 1.08)),
            gust_settle=gust_settle, width_base=wid_mg, blade_seed=166.0 + float(mgi166) * 1.91,
            x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.88,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_mg166,
            c_root=c_r166_mg_root,
            c_under=c_r166_mg_sage,
            c_mid=c_r166_mg_ochre if is_ochre_mg else c_r166_mg_olive,
            c_sun=c_r166_mg_sun if is_ochre_mg else c_r166_mg_ochre,
            c_edge=c_r166_mg_sun,
            alpha=0.72 if is_ochre_mg else 0.70,
            blade_seed=166.0 + float(mgi166) * 1.91,
            sun_boost=0.76 if is_ochre_mg else 0.62,
            edge_strength=0.38,
            haze_k=0.06, sky_hor=sky_hor,
            plane_bias=0.18 if is_ochre_mg else -0.10,
        )

    # Layer 2B-1c (Round 105): Softer, overlapping painterly golden-olive & warm-wheat horizon grass tuft clusters
    # breaking up the upper meadow horizon line organically along `_ridge_y` (locked to `t_wind` -> 0.0 hold drift!)
    rng_r105_hor = np.random.default_rng(1050503)
    c_r105_hor_wheat = np.array([0.892, 0.822, 0.412], dtype=np.float32)  # #E3D269 warm-wheat horizon tuft cluster
    c_r105_hor_olive = np.array([0.668, 0.654, 0.284], dtype=np.float32)  # #AAA748 painterly golden-olive horizon tuft
    for hci in range(22):
        u_hc = 0.03 + (float(hci) + float(rng_r105_hor.uniform(0.10, 0.90))) * (0.94 / 22.0)
        x_hc = u_hc * float(W)
        ry_hc = float(_ridge_y(x_hc, W, H))
        # Each cluster paints 2 overlapping soft-feathered curving tuft blades fanning gently above the ridge
        for sub_k in range(2):
            x_sub = x_hc + float(rng_r105_hor.uniform(-10.0, 10.0)) * s
            y_sub = ry_hc + float(rng_r105_hor.uniform(3.0, 16.0)) * s
            lean_hc = math.radians(float(rng_r105_hor.uniform(-22.0, -6.0)) if ((hci + sub_k) % 3 == 0) else float(rng_r105_hor.uniform(8.0, 32.0)))
            droop_hc = math.radians(float(rng_r105_hor.uniform(-38.0, -16.0)) if lean_hc < 0.0 else float(rng_r105_hor.uniform(18.0, 44.0)))
            len_hc = float(rng_r105_hor.uniform(44.0, 88.0)) * s
            wid_hc = float(rng_r105_hor.uniform(6.4, 11.4)) * s
            pose_hc = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x_sub, y_root=y_sub, depth=0.10 + 0.08 * sub_k, length=len_hc,
                base_angle_rad=-0.5 * math.pi + lean_hc, rest_droop_rad=droop_hc * 0.68,
                t_sec=t_wind, n_segments=5, stiffness=float(rng_r105_hor.uniform(0.84, 1.16)),
                gust_settle=gust_settle, width_base=wid_hc, blade_seed=105.0 + float(hci * 2 + sub_k) * 1.71,
                x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.74,
            )
            is_wheat_tuft = ((hci + sub_k) % 2 == 0)
            _draw_cantilever_ribbon_blade(
                canvas, pose_hc,
                c_root=_C_SAGE_LO,
                c_under=_C_MOSS_MID,
                c_mid=c_r105_hor_olive if is_wheat_tuft else _C_GOLDEN_SAGE,
                c_sun=c_r105_hor_wheat if is_wheat_tuft else _C_SUN_HI,
                c_edge=_C_WHEAT_TIP_HI if is_wheat_tuft else _C_SUN_EDGE,
                alpha=0.76, blade_seed=105.0 + float(hci * 2 + sub_k) * 1.71,
                sun_boost=0.80 if is_wheat_tuft else 0.66,
                edge_strength=0.38 if is_wheat_tuft else 0.26,
                haze_k=0.14, sky_hor=sky_hor,
                plane_bias=0.18 if is_wheat_tuft else -0.08,
            )

    # Layer 2B-2 (Tier 2): Mid-meadow nestling gouache grass tufts, wispy seed-heads & organic wildflower clusters
    for it in bg_items:
        kind = it[1]
        if kind == 0:
            (_, _, x0, y0, ang, droop, L_b, w_b, root_sh, tone_v, d_frac, stiff_b, b_seed, _) = it
            pose_m = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x0, y_root=y0, depth=d_frac, length=L_b,
                base_angle_rad=ang, rest_droop_rad=droop * 0.72,
                t_sec=t_wind, n_segments=6, stiffness=stiff_b,
                gust_settle=gust_settle, width_base=w_b * 1.12, blade_seed=b_seed,
                x_span=float(W), wind_amp=0.26,
            )
            c_rt = _C_SAGE_LO * (1.0 - root_sh) + (_C_MOSS_MID * 0.50 + _C_MOSS_DEEP * 0.50) * root_sh
            c_r114_ochre_mid = np.array([0.749, 0.663, 0.294], dtype=np.float32)  # #BFA94B Round 114 warm golden-ochre meadow midtone
            c_r114_ochre_tip = np.array([0.808, 0.745, 0.353], dtype=np.float32)  # #CEBE5A Round 114 bold sunlit golden-ochre grass tip
            right_bank_w = float(np.clip((x0 / max(float(W), 1.0) - 0.48) / 0.38, 0.0, 1.0))
            c_md = (
                (_C_MEADOW_GREEN * 0.58 + c_r83_gold_olive_m * 0.24 + c_r114_ochre_mid * 0.18) * (1.0 - tone_v)
                + (_C_MEADOW_FRESH * 0.32 + _C_OCHRE_MID * 0.38 + c_r114_ochre_mid * 0.30) * tone_v
            )
            c_sn = (
                (_C_OCHRE_MID * 0.54 + c_r114_ochre_tip * 0.46) * (1.0 - 0.56 * tone_v)
                + (_C_SUN_HI * 0.56 + c_r114_ochre_tip * 0.44) * (0.56 * tone_v)
            )
            if right_bank_w > 0.05 and d_frac < 0.62:
                c_sn = c_sn * (1.0 - 0.26 * right_bank_w) + c_r114_ochre_tip * (0.26 * right_bank_w)
            haze = max(0.0, 1.0 - d_frac / 0.24) * 0.10
            sun_l = float(np.clip(0.30 + 0.50 * tone_v + 0.10 * pose_m["wind_load"] + 0.06 * right_bank_w, 0.12, 0.90))
            _draw_cantilever_ribbon_blade(
                canvas, pose_m,
                c_root=c_rt, c_under=_C_MOSS_MID, c_mid=c_md, c_sun=c_sn, c_edge=_C_SUN_EDGE,
                alpha=0.84 + 0.08 * d_frac, blade_seed=b_seed,
                sun_boost=sun_l, edge_strength=0.28 * tone_v + 0.06 * right_bank_w,
                haze_k=haze, sky_hor=sky_hor,
                plane_bias=0.18 if tone_v > 0.58 else -0.16,
            )
        elif kind == 2:
            # Wispy grass seed-head on flexible cantilever stalk
            (_, _, x0, y0, ang, droop, L_b, w_b, root_sh, tone_v, d_frac, stiff_b, b_seed, _) = it
            pose_sh = tm.eval_05_03a_cantilever_blade_pose(
                x_root=x0, y_root=y0, depth=d_frac, length=L_b,
                base_angle_rad=ang, rest_droop_rad=droop * 0.72,
                t_sec=t_wind, n_segments=7, stiffness=stiff_b,
                gust_settle=gust_settle, width_base=w_b, blade_seed=b_seed,
                x_span=float(W), wind_amp=0.28,
            )
            _draw_cantilever_ribbon_blade(
                canvas, pose_sh,
                c_root=_C_MOSS_MID, c_under=_C_MOSS_MID, c_mid=_C_OCHRE_MID, c_sun=_C_SUN_HI, c_edge=_C_SUN_EDGE,
                alpha=0.82, blade_seed=b_seed, sun_boost=0.58, edge_strength=0.22,
                haze_k=max(0.0, 1.0 - d_frac / 0.25) * 0.10, sky_hor=sky_hor,
            )
            _draw_wispy_seed_head(canvas, pose_sh, s, draw_stamp, fp_b, blade_seed=b_seed)
        else:
            # Organic painterly white wildflower cluster (4-5 soft irregular gouache dabs, NOT mechanical pixel cross!)
            (_, _, fx, fy, frad, fang, fbi, fd_u, fseed) = it
            stalk_l = (20.0 + 34.0 * fd_u) * s
            pose_f = tm.eval_05_03a_cantilever_blade_pose(
                x_root=fx, y_root=fy + stalk_l, depth=fd_u, length=stalk_l,
                base_angle_rad=-0.5 * math.pi + 0.16, rest_droop_rad=0.14,
                t_sec=t_wind, n_segments=4, stiffness=0.92,
                gust_settle=gust_settle, width_base=2.0 * s, blade_seed=fseed,
                x_span=float(W), wind_amp=0.25,
            )
            tip_fx = float(pose_f["points"][-1, 0])
            tip_fy = float(pose_f["points"][-1, 1])
            fl_ivory_r114 = np.array([0.962, 0.950, 0.906], dtype=np.float32)  # #FBF7EC-derived Round 114 softly feathered cream-ivory gouache dab
            fl_ochre_r114 = np.array([0.851, 0.686, 0.290], dtype=np.float32)  # #D9AF4A subtle warm-ochre wildflower center
            f_col = (fl_ivory_r114 * (1.0 - 0.07 * (1.0 - fd_u)) + sky_hor * (0.07 * (1.0 - fd_u))).astype(np.float32)
            _draw_feathered_gouache_wildflower(
                canvas, tip_fx, tip_fy, max(frad * 0.86, 3.2 * s), fang, fseed,
                f_col, fl_ochre_r114, excl_m=wildflower_excl_mask, draw_calyx=False,
            )

    # Round 184: 5 delicate sunlit golden seed-head wisps across the mid-upper sunlit meadow ridge
    # (x in [0.16, 0.72], y in [0.34, 0.56], strictly above Amy's dress, face, and hair masks, on-2s wind-locked!)
    r184_seed_head_specs = (
        (0.20, 0.45, 58.0, 2.2, 0.16, 0.14, 1840.1),
        (0.32, 0.48, 62.0, 2.3, 0.18, 0.16, 1840.5),
        (0.45, 0.46, 60.0, 2.2, 0.15, 0.15, 1840.9),
        (0.57, 0.49, 64.0, 2.3, 0.17, 0.15, 1841.3),
        (0.68, 0.44, 56.0, 2.2, 0.14, 0.13, 1841.7),
    )
    c_r184_seed_gold = np.array([0.878, 0.816, 0.400], dtype=np.float32)  # #E0D066 sunlit golden seed-head stalk
    for sh184_u, sh184_v, sh184_len, sh184_w, sh184_lean, sh184_droop, sh184_sd in r184_seed_head_specs:
        sx_184 = sh184_u * float(W)
        ry_sh184 = float(_ridge_y(sx_184, W, H))
        sy_184 = float(np.clip(max(ry_sh184 + 14.0 * s, sh184_v * float(H)), 0.36 * float(H), 0.55 * float(H)))
        pose_sh184 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=sx_184, y_root=sy_184, depth=0.35, length=sh184_len * s,
            base_angle_rad=-0.5 * math.pi + sh184_lean, rest_droop_rad=sh184_droop * 0.72,
            t_sec=t_wind, n_segments=7, stiffness=0.86,
            gust_settle=gust_settle, width_base=sh184_w * s, blade_seed=sh184_sd,
            x_span=float(W), wind_amp=0.25,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_sh184,
            c_root=c_r184_sunlit_sage, c_under=c_r184_sunlit_sage,
            c_mid=c_r184_olive_ochre, c_sun=c_r184_seed_gold, c_edge=c_r184_seed_gold,
            alpha=0.78, blade_seed=sh184_sd, sun_boost=0.62, edge_strength=0.24,
            haze_k=0.06, sky_hor=sky_hor,
        )
        _draw_wispy_seed_head(canvas, pose_sh184, s, draw_stamp, fp_b, blade_seed=sh184_sd)

    # Layer 2C: Subtle warm golden-sunlit meadow ridge rim along the distant grass crest behind Amy
    ry_rm = _ridge_y(np.arange(W, dtype=np.float32), W, H)[None, :]
    crest_band = np.exp(-(((yy_fc - (ry_rm + 4.0 * s)) / max(12.5 * s, 1.0)) ** 2)).astype(np.float32)
    crest_sun = (0.68 + 0.32 * np.exp(-(((xx_fc / float(W) - 0.60) / 0.38) ** 2))).astype(np.float32)
    c_ridge_rim = np.array([0.896, 0.866, 0.512], dtype=np.float32)
    rim_w = (crest_band * crest_sun * 0.17)[..., None]
    canvas[:] = canvas * (1.0 - rim_w) + c_ridge_rim[None, None, :] * rim_w
    # Round 83 + Round 96 + Round 101: Mid/foreground meadow depth calibration (below upper golden-wheat crest, strictly BEFORE Amy)
    # easing the dark glaze directly behind Amy's dark hair bob into airy sunlit golden-ochre/warm-olive while locking daylight_arc_luma_std <= 0.0155!
    meadow_depth_m = np.clip((yy_fc / float(H) - 0.36) / 0.18, 0.0, 1.0).astype(np.float32)
    hair_bg_ease = np.exp(-(((xx_fc / float(W) - 0.83) / 0.18) ** 2 + ((yy_fc / float(H) - 0.68) / 0.18) ** 2)).astype(np.float32)
    meadow_rich_shade = (
        np.clip(0.285 + 0.125 * np.clip((yy_fc / float(H) - 0.54) / 0.36, 0.0, 1.0), 0.0, 0.41)
        * meadow_depth_m
        * (1.0 - 0.80 * hair_bg_ease)
    )
    c_r83_depth_glaze = np.array([0.256, 0.354, 0.132], dtype=np.float32)[None, None, :]  # #415A22 lush olive-moss depth
    canvas[:] = canvas * (1.0 - meadow_rich_shade[..., None]) + c_r83_depth_glaze * meadow_rich_shade[..., None]
    # Subtle warm sunlit golden-ochre kiss directly behind Amy's dark hair bob (strictly BEFORE Amy is painted!)
    c_r101_hair_sun_kiss = np.array([0.690, 0.642, 0.294], dtype=np.float32)[None, None, :]
    hair_kiss_w = (hair_bg_ease * meadow_depth_m * 0.22)[..., None]
    canvas[:] = canvas * (1.0 - hair_kiss_w) + c_r101_hair_sun_kiss * hair_kiss_w
    # Round 126: Airy sunlit warm-olive (#9EA648) & golden-wheat (#D8C864) backlighting gently cradling
    # Amy's lower dress perimeter & outer dark hair bob (strictly outside face_excl_mask, BEFORE Amy is painted!)
    c_r126_backlit_olive = np.array([0.568, 0.662, 0.272], dtype=np.float32)[None, None, :]  # #91A945 airy sunlit warm-olive backlight (G-R=0.094)
    c_r126_backlit_wheat = np.array([0.810, 0.752, 0.376], dtype=np.float32)[None, None, :]  # #CFC060 airy sunlit golden-wheat backlight
    dress_cradle_126 = np.exp(-(((xx_fc / float(W) - 0.36) / 0.18) ** 2 + ((yy_fc / float(H) - 0.86) / 0.11) ** 2)).astype(np.float32)
    hair_cradle_126 = np.exp(-(((xx_fc / float(W) - 0.86) / 0.11) ** 2 + ((yy_fc / float(H) - 0.76) / 0.14) ** 2)).astype(np.float32)
    r126_cradle_mask = (np.clip(np.maximum(dress_cradle_126, hair_cradle_126), 0.0, 1.0) * (~face_excl_mask).astype(np.float32) * meadow_depth_m)[..., None]
    c_r126_cradle_col = c_r126_backlit_olive * 0.58 + c_r126_backlit_wheat * 0.42
    canvas[:] = canvas * (1.0 - 0.16 * r126_cradle_mask) + c_r126_cradle_col * (0.16 * r126_cradle_mask)

    # Layer 2C-glints (Round 58): Delicate backlit wheat-gold grass-tip & seed-head glints along the upper
    # meadow crest & mid-right hill swaying on-2s with the cantilever wind solver (rendered strictly BEFORE
    # Amy so her sunlit face/cheek stays 100% unobstructed and `shot_05_03a_hold_max_abs_diff == 0.0`!)
    rng_wg = np.random.default_rng(5805031)
    for wgi in range(46):
        u_wg = 0.04 + (float(wgi) + float(rng_wg.uniform(0.12, 0.88))) * (0.92 / 46.0)
        x_wg = u_wg * float(W)
        ry_wg = float(_ridge_y(x_wg, W, H))
        is_crest_tip = (wgi % 3 != 2)
        d_wg = float(rng_wg.uniform(0.04, 0.18)) if is_crest_tip else float(rng_wg.uniform(0.18, 0.42))
        y_wg = ry_wg + 8.0 * s + d_wg * (float(H) * 0.72 - ry_wg)
        lean_wg = math.radians(float(rng_wg.uniform(14.0, 38.0)) if (wgi % 4 != 0) else float(rng_wg.uniform(-24.0, -8.0)))
        droop_wg = math.radians(float(rng_wg.uniform(26.0, 50.0)) if lean_wg >= 0.0 else float(rng_wg.uniform(-46.0, -24.0)))
        len_wg = float(rng_wg.uniform(34.0, 62.0)) * s
        wid_wg = float(rng_wg.uniform(3.2, 5.4)) * s
        pose_wg = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x_wg, y_root=y_wg, depth=0.10 + 0.30 * d_wg, length=len_wg,
            base_angle_rad=-0.5 * math.pi + lean_wg, rest_droop_rad=droop_wg * 0.68,
            t_sec=t_wind, n_segments=5, stiffness=float(rng_wg.uniform(0.84, 1.18)),
            gust_settle=gust_settle, width_base=wid_wg, blade_seed=58.0 + float(wgi) * 1.37,
            x_span=float(W), wind_amp=0.25,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_wg,
            c_root=_C_GOLDEN_SAGE,
            c_under=_C_HILL_GOLD_LO,
            c_mid=_C_HILL_GOLD_HI,
            c_sun=_C_WHEAT_GOLD_GLINT,
            c_edge=_C_WHEAT_TIP_HI,
            alpha=0.90, blade_seed=58.0 + float(wgi) * 1.37,
            sun_boost=0.92, edge_strength=0.58,
            haze_k=0.04, sky_hor=sky_hor,
            plane_bias=0.26,
        )
        # Delicate sunlit wheat-gold seed-head glint at alternating crest tips
        if wgi % 2 == 0:
            pts_wg = pose_wg["points"]
            tip_wx, tip_wy = float(pts_wg[-1, 0]), float(pts_wg[-1, 1])
            prv_wx, prv_wy = float(pts_wg[-2, 0]), float(pts_wg[-2, 1])
            ang_wt = math.atan2(tip_wy - prv_wy, tip_wx - prv_wx)
            draw_stamp(
                canvas, tip_wx, tip_wy,
                float(rng_wg.uniform(5.8, 8.8)) * s, float(rng_wg.uniform(2.4, 3.6)) * s,
                ang_wt, fp_b[wgi % len(fp_b)], _C_WHEAT_TIP_HI, alpha_scale=0.92,
            )

    # Keep sunlit meadow immediately framing Amy's slender neck & collarbone warm golden-olive (no murky dark pockets)
    u_fc_n = xx_fc / max(float(W), 1.0)
    v_fc_n = yy_fc / max(float(H), 1.0)
    neck_halo = np.exp(-(((u_fc_n - 0.585) / 0.062) ** 2 + ((v_fc_n - 0.818) / 0.105) ** 2)).astype(np.float32)
    lum_pre = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    lift_w = (np.clip((0.46 - lum_pre) / 0.16, 0.0, 1.0) * np.clip(neck_halo * 1.65, 0.0, 1.0))[..., None]
    if np.any(lift_w > 0.01):
        c_neck_lift = (0.55 * _C_SAGE_HI + 0.45 * _C_GOLDEN_SAGE).astype(np.float32)
        canvas[:] = canvas * (1.0 - lift_w) + c_neck_lift[None, None, :] * lift_w

    # Round 158: Meadow depth behind Amy's hair & shoulder — subtle warm ochre-olive sweeping brush clusters
    # (#B8AD44 / #8C9438 / #526226) and delicate pale wildflower/seedhead accents (#F8F4E6 / #E6D482)
    # painted strictly BEFORE Amy so her sunlit face/cheek & dark hair silhouette stay 100% crisp!
    rng_r158_bg = np.random.default_rng(1580503)
    c_r158_bg_ochre = np.array([0.722, 0.678, 0.267], dtype=np.float32)  # #B8AD44 warm ochre-olive sweeping cluster
    c_r158_bg_olive = np.array([0.549, 0.580, 0.220], dtype=np.float32)  # #8C9438 muted sage-olive depth sweep
    c_r158_bg_moss  = np.array([0.322, 0.384, 0.149], dtype=np.float32)  # #526226 soft deep-olive meadow trough
    c_r158_wf_petal = np.array([0.973, 0.957, 0.902], dtype=np.float32)  # #F8F4E6 delicate pale wildflower accent
    c_r158_wf_seed  = np.array([0.902, 0.831, 0.510], dtype=np.float32)  # #E6D482 delicate pale wheat seedhead accent
    r158_bg_sweeps = [
        (0.56, 0.48, 0.68, 0.44,  5.0, 14.0, 0),
        (0.62, 0.54, 0.76, 0.49,  6.0, 16.0, 1),
        (0.68, 0.42, 0.82, 0.38,  4.5, 13.5, 0),
        (0.73, 0.52, 0.88, 0.47,  6.5, 16.5, 1),
        (0.78, 0.44, 0.93, 0.40,  5.0, 14.5, 0),
        (0.82, 0.58, 0.96, 0.53,  6.0, 15.5, 2),
        (0.58, 0.60, 0.70, 0.56,  5.5, 15.0, 1),
        (0.66, 0.64, 0.80, 0.59,  6.0, 16.0, 0),
        (0.75, 0.68, 0.90, 0.63,  5.5, 15.5, 2),
        (0.84, 0.72, 0.97, 0.67,  5.0, 14.5, 1),
        (0.60, 0.40, 0.72, 0.37,  4.0, 12.5, 0),
        (0.76, 0.38, 0.90, 0.35,  4.2, 12.8, 0),
        (0.86, 0.48, 0.98, 0.44,  5.2, 14.2, 1),
        (0.88, 0.80, 0.98, 0.75,  4.8, 13.8, 2),
    ]
    r158_flt_b = brushes["flat"]
    r158_flt_v = brushes.get("flat_val")
    for si158, (u0_b, v0_b, u1_b, v1_b, sag_b, hw_b, kind_b) in enumerate(r158_bg_sweeps):
        col_b0 = c_r158_bg_ochre if kind_b == 0 else (c_r158_bg_olive if kind_b == 1 else c_r158_bg_moss)
        col_b1 = c_r158_bg_olive if kind_b == 0 else (c_r158_bg_ochre if kind_b == 1 else c_r158_bg_olive)
        bi_158 = si158 % len(r158_flt_b)
        draw_curved_stroke(
            canvas, u0_b * W, v0_b * H, u1_b * W, v1_b * H,
            sag_b * s, hw_b * s, r158_flt_b[bi_158], col_b0, col_b1, 0.24,
            val_mod_tex=(r158_flt_v[bi_158] if r158_flt_v is not None else None), val_strength=0.055,
        )
    # 6 delicate pale wildflower & seedhead accents behind Amy's hair & shoulder (strictly clear of face & hair)
    r158_bg_accents = [
        (0.585, 0.525, True),
        (0.652, 0.478, False),
        (0.738, 0.456, True),
        (0.826, 0.512, False),
        (0.892, 0.568, True),
        (0.934, 0.642, False),
    ]
    for ai158, (u_ac, v_ac, is_wf_ac) in enumerate(r158_bg_accents):
        ax_158 = u_ac * float(W)
        ay_158 = max(float(_ridge_y(ax_158, W, H)) + 16.0 * s, v_ac * float(H))
        if is_wf_ac:
            _draw_feathered_gouache_wildflower(
                canvas, ax_158, ay_158, float(rng_r158_bg.uniform(3.2, 4.4)) * s,
                float(rng_r158_bg.uniform(0.0, math.pi)), 158.0 + float(ai158) * 1.7,
                c_r158_wf_petal, c_r158_wf_seed, excl_m=wildflower_excl_mask, draw_calyx=False,
            )
        else:
            ang_ac = math.radians(float(rng_r158_bg.uniform(-38.0, -14.0)))
            draw_stamp(
                canvas, ax_158, ay_158,
                float(rng_r158_bg.uniform(6.4, 9.2)) * s, float(rng_r158_bg.uniform(2.2, 3.2)) * s,
                ang_ac, fp_b[ai158 % len(fp_b)], c_r158_wf_seed, alpha_scale=0.82,
            )

    # Layer 3: Sculpted painterly Amy character nestled inside the shadowed painterly hollow
    _paint_amy_placeholder(canvas, base_rgb, char_mask, sky, brushes, draw_curved_stroke, t_8fps=t_wind)

    # Layer 4 (Tier 3): Round 26 Textured hog-bristle flat-brush foreground grass tufts cradling Amy
    #   + Dedicated left-foreground botanical branching reed stalks (`_draw_branching_reed_stalk`)!
    #   Zero dark vector outlines, gentle natural breeze (wind_amp=0.25), 100% clear of Amy's face/cheek!
    for (depth_fg, x0, y0, ang, droop, L_f, w_f, stiff_f, tone_f, f_seed, flat_full_f) in fg_items:
        # Round 77: Skip foreground blades rooted directly across Amy's cohesive rounded dark hair mass
        # (reduces harsh dark grass lines slicing across her hair with ZERO hard rectangular clipping at 200%!)
        u_fg0 = float(x0) / max(float(W), 1.0)
        if 0.69 <= u_fg0 <= 0.875:
            continue
        # Round 96 + Round 144: Thin & soften dense fine-blade clutter directly crossing Amy's lower white
        # linen dress (u in [0.22, 0.56]) and sunlit cheek/hairline (u in [0.56, 0.69]) so her cream-white
        # dress and calm portrait silhouette read cleanly through bolder calligraphic foreground blades!
        in_torso_band = (0.22 <= u_fg0 <= 0.56)
        in_cheek_band = (0.56 < u_fg0 < 0.69)
        if in_torso_band and (tone_f < 0.68) and ((int(round(f_seed * 10.0)) % 5) in (0, 2, 4)):
            continue
        if in_cheek_band and ((int(round(f_seed * 10.0)) % 3) == 0):
            continue
        L_use = L_f * (0.72 if in_torso_band else (0.78 if in_cheek_band else 1.0))
        w_use = w_f * (0.74 if in_torso_band else (0.80 if in_cheek_band else 1.0))
        pose_fg = tm.eval_05_03a_cantilever_blade_pose(
            x_root=x0, y_root=y0, depth=depth_fg, length=L_use,
            base_angle_rad=ang, rest_droop_rad=droop * 0.72,
            t_sec=t_wind, n_segments=9, stiffness=stiff_f,
            gust_settle=gust_settle, width_base=w_use, blade_seed=f_seed,
            x_span=float(W), wind_amp=0.25, flat_brush_fullness=flat_full_f,
        )
        c_rt = _C_MOSS_MID if in_torso_band else (_C_MOSS_DEEP if depth_fg < 0.88 else _C_MOSS_MID)
        c_md = _C_SAGE_LO * (1.0 - tone_f) + (_C_SAGE_HI * 0.45 + _C_OCHRE_MID * 0.55) * tone_f
        c_sn = _C_OCHRE_MID * (1.0 - 0.65 * tone_f) + _C_SUN_HI * (0.65 * tone_f)
        sun_l = float(np.clip((0.50 if in_torso_band else 0.42) + 0.48 * tone_f + 0.10 * pose_fg["wind_load"], 0.24, 0.94))
        _draw_cantilever_ribbon_blade(
            canvas, pose_fg,
            c_root=c_rt, c_under=_C_SAGE_LO if in_torso_band else _C_MOSS_MID, c_mid=c_md, c_sun=c_sn, c_edge=_C_SUN_EDGE,
            alpha=0.80 if in_torso_band else 0.91, blade_seed=f_seed,
            sun_boost=sun_l, edge_strength=0.34 * tone_f,
            face_excl_mask=face_excl_mask,
            plane_bias=0.20 if tone_f > 0.56 else -0.18,
        )

    # Layer 4a (Round 26 + Round 77): Lush left-third (x ~ 0.00..0.34) & right-edge (x ~ 0.80..1.00)
    #   tall framing foreground grass clusters sweeping into the sky, cradling Amy in an intimate nested hollow!
    for stalk_spec in _build_branching_reed_stalks(W, H) + _build_round77_extra_framing_stalks(W, H):
        _draw_branching_reed_stalk(
            canvas, stalk_spec, W, H, t_wind=t_wind,
            gust_settle=gust_settle, face_excl_mask=face_excl_mask, alpha_scale=1.0,
        )

    # Layer 4a-crest (Round 42 + Round 63 + Round 77): Taller, fuller enveloping left-third & right-edge
    #   foreground grass clusters with deeper olive-moss shadow roots + sunlit golden-straw crests
    #   (strictly locked to cantilever t_wind -> zero boiling, 100% clear of Amy's face & hair core!)
    sunlit_crest_specs = [
        # (u_root, y_off, len_px, wid_px, lean_deg, droop_deg, stiff, seed)
        # Round 63 + Round 77 enveloping left-third tall blades sweeping high into sky (y ~ 0.18..0.32)
        (-0.012, 22.0, 565.0, 21.5,  18.0,  38.0, 1.06, 630.1),
        ( 0.032, 20.0, 528.0, 20.2,  24.0,  46.0, 1.02, 631.4),
        ( 0.082, 20.0, 488.0, 19.0,  28.0,  52.0, 0.98, 632.8),
        ( 0.142, 22.0, 462.0, 18.0,  22.0,  46.0, 0.96, 634.2),
        ( 0.212, 22.0, 438.0, 17.2,  26.0,  50.0, 0.94, 635.7),
        ( 0.278, 22.0, 412.0, 16.4, -18.0, -38.0, 0.94, 770.1),
        # Lower-left & mid-dress overlapping foreground tuck blades + right-flank framing blades
        ( 0.032, 18.0, 310.0, 15.8,  26.0,  58.0, 0.92, 420.1),
        ( 0.165, 20.0, 258.0, 14.4,  34.0,  64.0, 0.88, 421.7),
        ( 0.295, 18.0, 232.0, 14.0, -24.0, -54.0, 0.90, 423.3),
        ( 0.415, 22.0, 202.0, 13.4,  28.0,  56.0, 0.86, 425.9),
        ( 0.492, 22.0, 184.0, 12.6, -18.0, -46.0, 0.88, 637.3),
        ( 0.855, 20.0, 245.0, 14.6,  12.0,  28.0, 0.92, 427.5),
        ( 0.912, 18.0, 336.0, 16.8, -10.0, -24.0, 0.96, 429.1),
        ( 0.962, 20.0, 418.0, 18.4, -14.0, -32.0, 0.98, 431.4),
        # Round 66: Delicate golden-olive foreground nestling blades softly overlapping Amy's lower white dress hem
        # and outer lower edge of her dark hair (100% clear of her sunlit face oval & hair core!)
        ( 0.242, 20.0, 198.0, 10.6,  24.0,  50.0, 0.86, 660.2),
        ( 0.352, 22.0, 182.0,  9.8, -22.0, -46.0, 0.84, 661.5),
        ( 0.456, 20.0, 174.0,  9.6,  20.0,  44.0, 0.86, 662.9),
        ( 0.522, 22.0, 156.0,  9.2, -24.0, -48.0, 0.84, 664.1),
        ( 0.868, 18.0, 226.0, 11.2,  14.0,  34.0, 0.90, 665.4),
        ( 0.924, 18.0, 268.0, 12.2, -16.0, -38.0, 0.92, 666.8),
        # Round 71 + Round 77 + Round 79: Tall lush right-edge sunlit golden-olive framing plumes
        # extending gracefully into upper-right (y ~ 0.18..0.36) with broad curved gouache strokes,
        # without slicing darkly across Amy's cohesive rounded hair silhouette!
        ( 0.888, 20.0, 348.0, 17.6,  10.0,  24.0, 0.96, 711.6),
        ( 0.918, 18.0, 452.0, 19.2,  -8.0, -22.0, 0.98, 713.1),
        ( 0.946, 18.0, 528.0, 20.2, -12.0, -30.0, 1.00, 714.5),
        ( 0.974, 20.0, 578.0, 21.0, -16.0, -38.0, 1.02, 716.0),
        ( 0.996, 20.0, 608.0, 21.8, -20.0, -44.0, 1.04, 717.4),
        ( 0.902, 22.0, 318.0, 16.8,  16.0,  38.0, 0.94, 718.8),
        # Round 73 + Round 77: Taller lush olive-ochre foreground grass blades framing Amy's dress & flanks
        ( 0.148, 20.0, 382.0, 18.0,  22.0,  44.0, 0.96, 730.2),
        ( 0.228, 20.0, 326.0, 16.4,  18.0,  40.0, 0.94, 731.5),
        ( 0.326, 22.0, 282.0, 15.2, -18.0, -42.0, 0.92, 732.9),
        ( 0.442, 22.0, 224.0, 14.2,  22.0,  46.0, 0.88, 734.1),
        ( 0.836, 20.0, 262.0, 16.2,  14.0,  32.0, 0.94, 735.4),
        ( 0.934, 18.0, 438.0, 19.8, -14.0, -34.0, 1.00, 736.8),
        # Round 81: Lush far-left foreground framing grass (x ~ 0.0..0.26) — deeper olive-moss shadow-pocket
        # backing blades + taller sunlit golden-olive gouache stalks rising gracefully past the meadow horizon
        # and gently veiling Amy's lower dress (face/cheek/profile 100% unobstructed, exact hold preserved!)
        ( 0.014, 22.0, 412.0, 21.0,  16.0,  36.0, 1.00, 810.1),  # deep olive-moss shadow-pocket backing
        ( 0.068, 22.0, 378.0, 19.8,  20.0,  42.0, 0.98, 810.4),  # deep olive-moss shadow-pocket backing
        ( 0.128, 22.0, 344.0, 18.8,  18.0,  38.0, 0.96, 810.7),  # deep olive-moss shadow-pocket backing
        ( 0.192, 22.0, 312.0, 17.6, -14.0, -34.0, 0.94, 811.0),  # deep olive-moss shadow-pocket backing
        ( 0.008, 20.0, 648.0, 20.4,  15.0,  34.0, 1.06, 811.4),  # Round 93: slightly taller airy far-left sunlit stalk
        ( 0.054, 18.0, 618.0, 19.6,  21.0,  42.0, 1.04, 811.8),  # Round 93: slightly taller airy far-left sunlit stalk
        ( 0.106, 20.0, 586.0, 18.8,  24.0,  46.0, 1.02, 812.2),  # Round 93: slightly taller airy far-left sunlit stalk
        ( 0.164, 20.0, 550.0, 18.0,  19.0,  40.0, 1.00, 812.6),  # Round 93: slightly taller airy far-left sunlit stalk
        ( 0.222, 20.0, 492.0, 17.2,  16.0,  36.0, 0.98, 813.0),  # tall sunlit golden-olive stalk rising past horizon
        ( 0.254, 22.0, 464.0, 16.4, -14.0, -32.0, 0.96, 813.4),  # tall sunlit golden-olive stalk arching left
        ( 0.118, 20.0, 294.0, 14.8,  28.0,  54.0, 0.92, 813.8),  # gentle golden-olive veil over lower dress
        ( 0.184, 20.0, 268.0, 13.8,  30.0,  56.0, 0.90, 814.2),  # gentle golden-olive veil over lower dress
        ( 0.246, 20.0, 248.0, 13.0,  24.0,  48.0, 0.90, 814.6),  # gentle golden-olive veil over lower dress
        # Round 92: 6 delicate foreground sunlit olive-gold grass blades gently tucked across Amy's lower dress
        # waist/hem (u ~ 0.21..0.49) and outer dark hair edge (u ~ 0.88..0.92), 100% clear of face_excl_mask!
        ( 0.215, 22.0, 188.0,  8.6,  26.0,  52.0, 0.86, 920.1),  # delicate sunlit olive-gold tuck over lower dress hem
        ( 0.318, 22.0, 176.0,  8.2, -20.0, -44.0, 0.84, 920.5),  # delicate sunlit olive-gold tuck over mid-dress waist
        ( 0.405, 22.0, 168.0,  8.0,  22.0,  46.0, 0.85, 920.9),  # delicate sunlit olive-gold tuck over upper-waist hem
        ( 0.482, 22.0, 152.0,  7.6, -24.0, -48.0, 0.84, 921.3),  # delicate sunlit olive-gold tuck left of collarbone
        ( 0.876, 20.0, 212.0,  9.2,  14.0,  32.0, 0.88, 921.7),  # delicate sunlit olive-gold tuck across outer dark hair edge
        ( 0.916, 20.0, 238.0,  9.6, -18.0, -38.0, 0.90, 922.1),  # delicate sunlit olive-gold tuck framing far outer hair edge
        # Round 103: 5 delicate sunlit golden-ochre foreground blades sweeping gracefully across the lower edge
        # of Amy's white dress (strictly locked to cantilever wind phase -> 0.0 hold drift, 100% clear of face!)
        ( 0.168, 22.0, 166.0,  7.6,  28.0,  54.0, 0.86, 1030.1),
        ( 0.258, 22.0, 158.0,  7.4,  24.0,  48.0, 0.85, 1030.5),
        ( 0.342, 22.0, 148.0,  7.0, -22.0, -44.0, 0.84, 1030.9),
        ( 0.426, 22.0, 142.0,  6.8,  20.0,  42.0, 0.84, 1031.3),
        ( 0.464, 22.0, 134.0,  6.6, -18.0, -38.0, 0.83, 1031.7),
        # Round 105: Gentle warm-olive grass blades curving around Amy's shoulder & dark hair perimeter
        # (strictly clear of her sunlit face/cheek via `face_excl_mask` & locked to cantilever `t_wind`!)
        ( 0.556, 22.0, 128.0,  6.6, -24.0, -44.0, 0.86, 1050.1),  # gentle warm-olive blade curving around lower shoulder perimeter
        ( 0.572, 22.0, 118.0,  6.2, -20.0, -40.0, 0.85, 1050.5),  # soft collarbone/shoulder perimeter tuck
        ( 0.844, 20.0, 192.0,  8.4,  20.0,  38.0, 0.88, 1050.9),  # warm-olive grass curving gently along lower-right hair perimeter
        ( 0.864, 20.0, 214.0,  8.8,  16.0,  34.0, 0.89, 1051.3),  # warm-olive grass cradling outer right hair curve
        ( 0.894, 20.0, 232.0,  9.0, -14.0, -32.0, 0.90, 1051.7),  # gentle counter-curving blade hugging far hair edge
        ( 0.932, 20.0, 254.0,  9.4, -18.0, -36.0, 0.91, 1052.1),  # soft golden-olive outer hair perimeter blade
        # Round 109: Delicate warm-ochre grass tips cleanly overlapping Amy's lower hair edge & shoulder
        # (strictly clear of her sunlit face/cheek via `face_excl_mask` & locked to cantilever `t_wind` -> 0.0 hold drift!)
        ( 0.538, 22.0, 134.0,  6.0, -22.0, -40.0, 0.86, 1090.1),  # delicate warm-ochre tip overlapping lower shoulder edge
        ( 0.562, 22.0, 122.0,  5.8, -18.0, -36.0, 0.85, 1090.5),  # delicate warm-ochre tip hugging collarbone/shoulder edge
        ( 0.786, 22.0, 152.0,  6.4,  22.0,  42.0, 0.88, 1090.9),  # delicate warm-ochre grass tip overlapping lower hair edge
        ( 0.822, 22.0, 168.0,  6.8,  18.0,  36.0, 0.89, 1091.3),  # delicate warm-ochre grass tip nestling lower-right hair edge
        ( 0.856, 20.0, 184.0,  7.0, -14.0, -30.0, 0.90, 1091.7),  # delicate warm-ochre tip curving over outer lower hair edge
        # Round 116: 5 airy sunlit golden-olive grass stems weaving gently across Amy's lower dress skirt/hip
        # (locked to cantilever `t_wind` -> 0.0 hold drift, 100% clear of sunlit face/cheek & dark-indigo hair!)
        ( 0.145, 20.0, 184.0,  6.4,  24.0,  46.0, 0.86, 1160.1),  # airy sunlit golden-olive stem across lower-left skirt
        ( 0.232, 20.0, 174.0,  6.0, -20.0, -40.0, 0.85, 1160.5),  # airy sunlit golden-olive stem across skirt hip fold
        ( 0.308, 22.0, 166.0,  5.8,  22.0,  42.0, 0.85, 1160.9),  # airy sunlit golden-olive stem weaving across mid-skirt
        ( 0.376, 22.0, 158.0,  5.6, -18.0, -38.0, 0.84, 1161.3),  # airy sunlit golden-olive stem across lower waist/hip
        ( 0.438, 22.0, 148.0,  5.4,  18.0,  36.0, 0.84, 1161.7),  # airy sunlit golden-olive stem across upper hip hem
        # Round 118: 4 airy golden-olive grass stalks framing the far-left & lower-right meadow corners
        # (locked to cantilever `t_wind` -> 0.0 hold drift, strictly respecting face_excl_mask & wildflower_excl_mask!)
        ( 0.018, 20.0, 446.0, 10.6,  19.0,  40.0, 0.94, 1180.1),  # airy far-left corner golden-olive framing stalk
        ( 0.048, 18.0, 388.0,  9.8,  25.0,  48.0, 0.92, 1180.5),  # airy far-left lower-corner golden-olive stalk
        ( 0.942, 18.0, 294.0,  9.4, -18.0, -36.0, 0.92, 1180.9),  # airy lower-right corner golden-olive framing stalk
        ( 0.978, 18.0, 348.0, 10.2, -22.0, -42.0, 0.94, 1181.3),  # airy far-right lower-corner golden-olive stalk
        # Round 120: 4 delicate sunlit golden-straw grass blades arching lightly over Amy's lower skirt hem
        # (locked to cantilever `t_wind` -> 0.0 hold drift, strictly clear of sunlit face/cheek via face_excl_mask!)
        ( 0.126, 22.0, 154.0,  4.8,  26.0,  48.0, 0.86, 1200.1),  # delicate golden-straw blade arching over far-left skirt hem
        ( 0.208, 22.0, 148.0,  4.6, -22.0, -42.0, 0.85, 1200.5),  # delicate golden-straw blade arching over lower skirt fold
        ( 0.286, 24.0, 142.0,  4.5,  24.0,  44.0, 0.85, 1200.9),  # delicate golden-straw blade arching over mid-lower skirt hem
        ( 0.398, 24.0, 136.0,  4.4, -20.0, -38.0, 0.84, 1201.3),  # delicate golden-straw blade arching over hip/skirt lower hem
        # Round 124: 5 lush arching left & mid-left foreground grass blades with warm sunlit golden-ochre edges
        # (#D6C25C) against deeper warm olive-moss stems (#425224) layering over Amy's lower white dress
        # (face_excl_mask & wildflower_excl_mask 100% intact, locked to cantilever t_wind -> 0.0 hold drift!)
        ( 0.042, 20.0, 342.0, 11.4,  24.0,  46.0, 0.94, 1240.1),  # lush left-foreground arching blade
        ( 0.108, 20.0, 286.0, 10.2,  26.0,  50.0, 0.92, 1240.5),  # lush left-mid foreground arching blade
        ( 0.182, 22.0, 224.0,  8.8,  22.0,  44.0, 0.90, 1240.9),  # mid-left foreground blade over lower dress hem
        ( 0.268, 22.0, 186.0,  7.6, -20.0, -40.0, 0.88, 1241.3),  # mid-left counter-arching blade over lower dress
        ( 0.358, 24.0, 162.0,  6.8,  22.0,  42.0, 0.86, 1241.7),  # mid-dress foreground layering blade
        # Round 128: Bold foreground arch of tall, broad-brush curving meadow blades on the left third sweeping
        # UP PAST THE HORIZON LINE into the open cerulean sky, plus organic golden-olive & deep-moss blades
        # overlapping Amy's lower skirt (strictly locked to cantilever t_wind -> 0.0 hold drift, face 100% clear!)
        ( 0.032, 16.0, 568.0, 14.2,  16.0,  34.0, 0.95, 1280.1),  # tall broad-brush left-third arch sweeping past horizon
        ( 0.084, 16.0, 542.0, 13.6,  21.0,  42.0, 0.94, 1280.5),  # tall left-third curving reed crossing horizon into sky
        ( 0.146, 18.0, 512.0, 12.6,  24.0,  46.0, 0.93, 1280.9),  # mid-left broad curving arch breaking horizon line
        ( 0.212, 18.0, 486.0, 11.4,  18.0,  38.0, 0.92, 1281.3),  # inner left-third tall horizon-breaking meadow blade
        ( 0.062, 18.0, 524.0, 12.2, -10.0, -24.0, 0.94, 1281.7),  # counter-curving far-left broad blade crossing sky
        ( 0.158, 22.0, 198.0,  9.2,  26.0,  48.0, 0.90, 1282.1),  # organic deep-moss & golden-olive blade overlapping skirt hem
        ( 0.244, 22.0, 182.0,  8.6,  22.0,  42.0, 0.89, 1282.5),  # organic skirt-overlapping golden-olive blade
        ( 0.332, 24.0, 168.0,  8.0, -18.0, -36.0, 0.88, 1282.9),  # counter-sweeping deep-moss blade over lower skirt
        ( 0.422, 24.0, 154.0,  7.4,  20.0,  38.0, 0.87, 1283.3),  # organic golden-olive blade tucking across lower waist/skirt
        # Round 130: 7 taller lush golden-olive / deep-moss foreground grass blades weaving softly across the
        # lower third of Amy's white linen dress and waist (face_excl_mask & hair 100% clear, exact hold stillness 0.0!)
        ( 0.136, 20.0, 244.0,  9.4,  22.0,  42.0, 0.91, 1300.1),  # tall lush golden-olive blade weaving over lower skirt hem
        ( 0.198, 20.0, 232.0,  8.8, -16.0, -34.0, 0.90, 1300.5),  # tall counter-arching deep-moss blade across lower skirt
        ( 0.256, 20.0, 224.0,  8.6,  24.0,  44.0, 0.90, 1300.9),  # tall golden-olive foreground blade over mid-lower dress
        ( 0.314, 22.0, 214.0,  8.2,  18.0,  36.0, 0.89, 1301.3),  # tall nestled grass blade weaving across lower dress fold
        ( 0.372, 22.0, 208.0,  8.0, -20.0, -38.0, 0.89, 1301.7),  # tall counter-sweeping blade across Amy's lower waist
        ( 0.434, 22.0, 198.0,  7.8,  20.0,  38.0, 0.88, 1302.1),  # tall golden-olive blade nestling waist & lower torso
        ( 0.492, 22.0, 188.0,  7.4, -18.0, -34.0, 0.88, 1302.5),  # tall deep-moss blade tucking softly across waist edge
        # Round 146: Bold, broad-brush curving golden-olive & sunlit-ochre grass ribbons rising higher in the
        # left foreground (extending cleanly into the sky band on the left third) + sweeping softly across the
        # lower foreground over Amy's dress (face_excl_mask 100% unobstructed, exact hold stillness 0.0!)
        ( 0.016, 16.0, 668.0, 16.8,  17.0,  36.0, 1.04, 1460.1),  # bold tall left-foreground ribbon rising high into sky
        ( 0.068, 16.0, 636.0, 16.0,  22.0,  44.0, 1.02, 1460.5),  # bold tall left-foreground sunlit-ochre ribbon
        ( 0.124, 18.0, 598.0, 15.2,  25.0,  48.0, 1.00, 1460.9),  # bold tall mid-left golden-olive ribbon crossing sky
        ( 0.186, 18.0, 554.0, 14.4,  20.0,  40.0, 0.98, 1461.3),  # tall left-third curving ribbon entering sky band
        ( 0.248, 20.0, 512.0, 13.6, -15.0, -34.0, 0.96, 1461.7),  # counter-curving left-third golden-olive ribbon
        ( 0.148, 22.0, 228.0, 10.4,  26.0,  48.0, 0.90, 1462.1),  # broad golden-olive ribbon sweeping over lower skirt
        ( 0.236, 22.0, 212.0,  9.8,  24.0,  44.0, 0.89, 1462.5),  # sunlit-ochre ribbon sweeping across lower dress fold
        ( 0.326, 22.0, 196.0,  9.2, -20.0, -40.0, 0.88, 1462.9),  # counter-sweeping golden-olive ribbon over lower dress
        ( 0.418, 22.0, 182.0,  8.6,  22.0,  42.0, 0.87, 1463.3),  # soft sunlit-ochre ribbon over lower dress waist
        # Round 148: Strengthened tall arched foreground grass blades on the left third (warm golden-ochre sunlit edges
        # + deep olive undersides) & soft overlapping grass tufts along Amy's dress/hair perimeter (face_excl_mask 100% clear!)
        ( 0.036, 15.0, 682.0, 17.2,  19.0,  40.0, 1.05, 1480.1),  # tall arched left-edge golden-ochre/deep-olive framing blade
        ( 0.098, 16.0, 646.0, 16.4,  24.0,  46.0, 1.03, 1480.5),  # tall arched left-third sunlit-ochre framing blade
        ( 0.158, 17.0, 608.0, 15.4,  21.0,  42.0, 1.00, 1480.9),  # tall arched left-third counter-weighted framing blade
        ( 0.222, 18.0, 562.0, 14.2, -16.0, -36.0, 0.98, 1481.3),  # arching inner left-third framing blade framing sky
        ( 0.194, 22.0, 218.0,  9.6,  24.0,  44.0, 0.89, 1481.7),  # nestled tuft overlapping lower-left dress perimeter
        ( 0.292, 22.0, 202.0,  9.0, -18.0, -36.0, 0.88, 1482.1),  # nestled tuft weaving over mid-lower dress hem
        ( 0.388, 22.0, 188.0,  8.4,  20.0,  38.0, 0.87, 1482.5),  # nestled tuft cradling lower waist perimeter
        ( 0.848, 20.0, 246.0,  9.2, -22.0, -40.0, 0.90, 1482.9),  # nestled tuft framing outer dark hair perimeter
        ( 0.896, 20.0, 268.0,  9.8, -18.0, -34.0, 0.91, 1483.3),  # nestled right-side tuft framing outer hair edge
        # Round 150: 6 broader curving golden-ochre/olive grass-blade ribbons sweeping diagonally across Amy's
        # lower dress hem (strictly respecting face_excl_mask, locked to cantilever t_wind -> 0.0 hold drift!)
        ( 0.146, 22.0, 242.0, 13.0,  28.0,  50.0, 0.92, 1500.1),  # broad curving golden-ochre ribbon over lower-left hem
        ( 0.214, 22.0, 228.0, 12.4,  26.0,  46.0, 0.90, 1500.5),  # broad curving olive-gold ribbon across lower skirt fold
        ( 0.282, 22.0, 214.0, 11.8, -22.0, -42.0, 0.89, 1500.9),  # counter-sweeping golden-ochre ribbon over mid-hem
        ( 0.354, 22.0, 204.0, 11.4,  24.0,  44.0, 0.89, 1501.3),  # sweeping olive-gold ribbon cradling lower bodice hem
        ( 0.428, 22.0, 192.0, 10.8, -20.0, -38.0, 0.88, 1501.7),  # soft sunlit-ochre ribbon across lower waist hem
        ( 0.872, 20.0, 264.0, 11.8, -24.0, -42.0, 0.91, 1502.1),  # broad curving right-side golden-olive ribbon framing hair
        # Round 152: 8 bolder, taller arching golden-ochre (#C4BC52–#D4CA64) and olive-moss (#5B6E2E–#465822)
        # foreground grass blades sweeping across the left third and lower-right foreground, weaving naturally
        # in front of Amy's white dress skirt while keeping her sunlit face/cheek 100% clear (face_excl_mask!)
        ( 0.044, 24.0, 326.0, 14.8,  28.0,  52.0, 0.92, 1520.1),  # tall sweeping left-third golden-ochre arch
        ( 0.102, 24.0, 312.0, 14.2,  26.0,  48.0, 0.91, 1520.5),  # tall left-third olive-moss counter-arch
        ( 0.168, 22.0, 286.0, 13.6,  25.0,  46.0, 0.90, 1520.9),  # tall golden-ochre blade weaving over left skirt
        ( 0.236, 22.0, 254.0, 12.8,  22.0,  42.0, 0.89, 1521.3),  # olive-moss blade weaving over lower-left dress hem
        ( 0.296, 22.0, 226.0, 12.2, -18.0, -36.0, 0.88, 1521.7),  # golden-ochre blade weaving across mid skirt crease
        ( 0.848, 22.0, 248.0, 13.0, -14.0, -26.0, 0.90, 1522.1),  # lower-right olive-moss framing arch (100% clear of face)
        ( 0.896, 20.0, 294.0, 13.8, -16.0, -30.0, 0.91, 1522.5),  # tall lower-right golden-ochre arch framing hair
        ( 0.934, 20.0, 324.0, 14.4, -22.0, -44.0, 0.92, 1522.9),  # tall far-right olive-moss framing arch
        # Round 154: Bold foreground grass depth & framing — tall broad-brush dark-olive (#2E3F18 / #3E5222) and
        # sunlit-sage (#8FA246 / #B8BE58) curved clump on the left third & bottom-left (reaching past meadow horizon),
        # plus crisp dark-olive tufts partially overlapping Amy's lower skirt & framing her shoulder/neck (face 100% clear!)
        ( 0.022, 24.0, 352.0, 15.6,  24.0,  46.0, 0.93, 1540.1),  # tall far-left dark-olive blade reaching past horizon
        ( 0.068, 24.0, 342.0, 15.0,  28.0,  52.0, 0.92, 1540.5),  # tall left-third sunlit-sage curved arch past horizon
        ( 0.118, 24.0, 326.0, 14.6,  25.0,  48.0, 0.92, 1540.9),  # tall left-third dark-olive broad grass clump
        ( 0.172, 22.0, 294.0, 13.8,  23.0,  44.0, 0.91, 1541.3),  # bottom-left sunlit-sage arch framing left skirt
        ( 0.224, 22.0, 252.0, 13.0,  20.0,  40.0, 0.90, 1541.7),  # bottom-left dark-olive tuft overlapping lower-left skirt
        ( 0.278, 22.0, 186.0, 10.4, -16.0, -34.0, 0.89, 1542.1),  # crisp dark-olive tuft overlapping mid-left skirt
        ( 0.342, 22.0, 178.0, 10.0,  18.0,  36.0, 0.89, 1542.5),  # crisp dark-olive tuft overlapping lower skirt hem
        ( 0.418, 22.0, 172.0,  9.6, -18.0, -36.0, 0.88, 1542.9),  # crisp dark-olive tuft nestling lower waist/skirt
        ( 0.518, 22.0, 168.0,  9.4, -15.0, -30.0, 0.88, 1543.3),  # crisp dark-olive tuft framing Amy's shoulder/neck
        ( 0.864, 20.0, 238.0, 12.6, -18.0, -34.0, 0.90, 1543.7),  # dark-olive & sunlit-sage right framing tuft behind hair
        # Round 156: Enveloping left/right foreground broad-brush olive/ochre grass tufts overlapping the horizon
        # and dress hem so Amy feels deeply nestled in the meadow (face_excl_mask keeps sunlit cheek 100% clear!)
        ( 0.036, 24.0, 386.0, 16.4,  24.0,  46.0, 0.93, 1560.1),  # tall sweeping far-left olive-ochre tuft past horizon
        ( 0.092, 24.0, 368.0, 15.8,  28.0,  52.0, 0.92, 1560.5),  # tall sweeping left-third warm-ochre arch past horizon
        ( 0.156, 22.0, 334.0, 14.8,  25.0,  48.0, 0.91, 1560.9),  # tall left-third deep-olive tuft crossing horizon & hem
        ( 0.194, 22.0, 268.0, 13.4,  14.0,  28.0, 0.90, 1561.3),  # broad sunlit-ochre tuft overlapping lower-left dress hem
        ( 0.236, 22.0, 174.0, 10.6, -18.0, -36.0, 0.89, 1561.7),  # broad olive-moss tuft nestling lower-left dress hem
        ( 0.218, 22.0, 152.0, 10.0, -14.0, -28.0, 0.89, 1562.1),  # warm-ochre & olive tuft cradling lower-left dress hem
        ( 0.884, 20.0, 286.0, 13.6, -18.0, -34.0, 0.91, 1562.5),  # tall right-foreground olive-moss tuft behind hair
        ( 0.946, 20.0, 344.0, 15.0, -24.0, -46.0, 0.92, 1562.9),  # tall far-right sunlit-ochre framing arch
        # Round 158 (+ Round 160 hem trim so mid-lower torso white dress reads cleanly): 6 richer golden-olive
        # (#B8AF46 / #CEBF56) and deep-moss (#263612 / #475A22) foreground grass tufts hugging the lower dress hem
        ( 0.248, 22.0, 144.0,  9.8,  16.0,  32.0, 0.90, 1580.1),  # deep-moss tuft hugging lower-left dress hem
        ( 0.296, 22.0, 132.0,  9.4, -14.0, -28.0, 0.90, 1580.5),  # golden-olive tuft hugging lower-left/mid dress hem
        ( 0.356, 22.0, 124.0,  9.0,  18.0,  34.0, 0.89, 1580.9),  # deep-moss tuft hugging lower-mid dress hem
        ( 0.412, 22.0, 128.0,  9.2, -16.0, -32.0, 0.89, 1581.3),  # golden-olive tuft hugging lower dress hem
        ( 0.468, 22.0, 122.0,  8.8,  14.0,  28.0, 0.88, 1581.7),  # deep-moss tuft nestling lower-right dress hem
        ( 0.512, 22.0, 118.0,  8.6, -15.0, -30.0, 0.88, 1582.1),  # golden-olive tuft near lower dress/shoulder hem
        # Round 160: 5 bold left-third arching foreground grass blades rising into the airy dusty-cerulean sky
        # for a stronger botanical left-foreground silhouette (strictly left-third u <= 0.20, 100% clear of dress/face!)
        ( 0.028, 24.0, 412.0, 16.2,  22.0,  42.0, 0.94, 1600.1),  # tall far-left olive-moss botanical arch into cerulean sky
        ( 0.074, 24.0, 398.0, 15.6,  26.0,  48.0, 0.93, 1600.5),  # tall left-third sunlit golden-ochre arch into cerulean sky
        ( 0.118, 24.0, 384.0, 15.2,  24.0,  46.0, 0.93, 1600.9),  # tall left-third deep olive-moss botanical arch past horizon
        ( 0.158, 22.0, 362.0, 14.6,  27.0,  50.0, 0.92, 1601.3),  # bold left-third golden-ochre arching blade into sky
        ( 0.194, 22.0, 336.0, 14.0,  21.0,  40.0, 0.91, 1601.7),  # left-third olive-moss framing arch above meadow crest
        # Round 162: (a) 4 taller sunlit golden-olive grass blades with warm-ochre tips tucking Amy's right dark hair
        # silhouette organically into the meadow (face_excl_mask 100% clear!), and (b) 4 varied-width left-third
        # arching foreground blades with golden-straw sunlit rims (strictly locked to t_wind -> exact 0.0 hold stillness!)
        ( 0.776, 20.0, 268.0, 10.8, -16.0, -32.0, 0.91, 1620.1),  # right hair-tuck sunlit golden-olive blade with warm-ochre tip
        ( 0.822, 20.0, 296.0, 12.2, -19.0, -38.0, 0.91, 1620.5),  # tall right hair-tuck golden-olive blade curving over outer hair
        ( 0.868, 20.0, 322.0, 13.4, -21.0, -42.0, 0.92, 1620.9),  # taller right hair-tuck olive-ochre blade framing crown silhouette
        ( 0.910, 20.0, 344.0, 14.2, -24.0, -46.0, 0.92, 1621.3),  # far-right tall sunlit golden-olive arch with warm-ochre tip
        ( 0.048, 24.0, 418.0,  9.4,  21.0,  40.0, 0.93, 1621.7),  # slender left-third golden-straw sunlit rim arch into sky
        ( 0.098, 24.0, 392.0, 16.6,  27.0,  50.0, 0.93, 1622.1),  # broad left-third arching foreground blade with golden-straw rim
        ( 0.142, 22.0, 372.0, 11.2,  23.0,  44.0, 0.92, 1622.5),  # medium-slender left-third golden-straw sunlit arch
        ( 0.184, 22.0, 346.0, 15.0,  28.0,  52.0, 0.91, 1622.9),  # broad left-third arching blade with warm golden-straw sunlit rim
        # Round 164: 5 slightly taller, more prominent left-side arching golden-olive meadow reed stalks rising gently
        # across the left horizon into the lower pale sky (strictly left-side u <= 0.18, face/torso 100% clear, exact 0.0 hold!)
        ( 0.024, 22.0, 476.0, 13.8,  20.0,  38.0, 0.95, 1640.1),  # tall far-left arching golden-olive reed stalk into pale sky
        ( 0.062, 22.0, 458.0, 14.4,  23.0,  44.0, 0.94, 1640.5),  # tall left-side arching golden-olive meadow reed past horizon
        ( 0.104, 20.0, 444.0, 13.2,  25.0,  46.0, 0.94, 1640.9),  # graceful left-third arching golden-olive reed stalk into sky
        ( 0.138, 20.0, 430.0, 12.6,  27.0,  48.0, 0.93, 1641.3),  # prominent left-side olive-ochre arching reed across horizon
        ( 0.172, 20.0, 412.0, 11.8,  24.0,  44.0, 0.93, 1641.7),  # inner-left arching golden-olive reed framing pale sky horizon
        # Round 166: 6 taller arching broad-brush foreground/midground meadow reeds along the left (u <= 0.15)
        # and far-right (u >= 0.87) flanks rising organically across the meadow-sky horizon line (deep-moss &
        # sunlit olive-gold stalks; Amy's sunlit face/cheek 100% unobstructed, exact 0.0 hold stillness!)
        ( 0.018, 20.0, 504.0, 14.8,  19.0,  36.0, 0.95, 1660.1),  # tall far-left sunlit olive-gold broad-brush reed across horizon
        ( 0.054, 20.0, 492.0, 15.2,  22.0,  42.0, 0.94, 1660.5),  # tall left-flank deep-moss & olive-gold arching stalk into sky
        ( 0.094, 18.0, 476.0, 13.8,  24.0,  44.0, 0.94, 1660.9),  # tall left-third sunlit olive-gold arching reed past horizon
        ( 0.148, 18.0, 456.0, 13.2,  26.0,  46.0, 0.93, 1661.3),  # arching left-flank olive-gold & moss reed framing sky bowl
        ( 0.932, 20.0, 448.0, 13.6, -10.0, -18.0, 0.94, 1661.7),  # tall far-right sunlit olive-gold reed rising across right horizon (clear of hair crown)
        ( 0.974, 20.0, 472.0, 14.6, -12.0, -22.0, 0.95, 1662.1),  # tall far-right deep-moss & olive-gold arching stalk into right sky
        # Round 168: 6 bolder, lush arching broad-brush foreground grass stalks on the lower-left and mid-left
        # (u in [0.06, 0.25], sunlit golden-ochre highlights #DFCE5C / #C4AE42 + deep olive-moss undersides #1E330D / #2D4C15,
        # locked to 8fps breeze `t_wind`) weaving lightly across the lower-left edge of Amy's white dress while keeping
        # her entire sunlit face/cheek/neck & upper torso (u >= 0.28) 100% clear (clean linen >= 0.46, hold == 0.0!)
        ( 0.068, 24.0, 396.0, 16.4,  24.0,  42.0, 0.94, 1680.1),  # bold lower-left deep-moss & golden-ochre broad-brush arching stalk
        ( 0.112, 22.0, 372.0, 15.8,  26.0,  46.0, 0.94, 1680.5),  # lush lower-left sunlit golden-ochre broad stalk arching right
        ( 0.156, 22.0, 344.0, 15.2,  28.0,  48.0, 0.93, 1680.9),  # mid-left arching deep-moss & ochre stalk grazing lower-left dress hem
        ( 0.194, 20.0, 292.0, 14.4,  26.0,  44.0, 0.93, 1681.3),  # lower-left foreground golden-ochre stalk weaving lightly over dress edge
        ( 0.226, 20.0, 248.0, 13.4,  22.0,  38.0, 0.92, 1681.7),  # lower-left dress-edge deep-moss & golden-ochre foreground tuft stalk
        ( 0.252, 22.0, 210.0, 12.6,  18.0,  32.0, 0.92, 1682.1),  # gentle inner lower-left sunlit golden-ochre hem blade (stops well left of torso)
        # Round 172: 6 taller, arching sunlit golden-olive (#C6BC56 / #AEB04A) and deep-moss (#5B6E32) broad-brush
        # grass blades rising from the bottom-left foreground (x ~ 0.06..0.26) to deepen the nestled-in-tall-meadow
        # frame while keeping Amy's sunlit face/cheek 100% unobstructed and preserving clean_linen >= 0.46 & hold == 0.0!
        ( 0.064, 22.0, 442.0, 15.6,  18.0,  34.0, 0.94, 1720.1),  # tall bottom-left sunlit golden-olive (#C6BC56) arching foreground blade
        ( 0.098, 22.0, 412.0, 15.2,  19.0,  36.0, 0.94, 1720.5),  # tall left-third deep-moss (#5B6E32) arching foreground frame blade
        ( 0.136, 20.0, 368.0, 14.6,  20.0,  36.0, 0.93, 1720.9),  # left-third sunlit golden-olive (#AEB04A) broad-brush arching blade
        ( 0.176, 20.0, 276.0, 13.8,  18.0,  32.0, 0.93, 1721.3),  # mid-left deep-moss & golden-olive arching foreground blade
        ( 0.212, 20.0, 212.0, 13.0,  15.0,  26.0, 0.92, 1721.7),  # lower-left sunlit golden-olive (#C6BC56) arching foreground blade
        ( 0.246, 22.0, 162.0, 12.2,  12.0,  22.0, 0.92, 1722.1),  # inner-left deep-moss & golden-olive foreground hem framing blade
        # Round 174: 4 slightly broader dark-olive (#3B4B1E) / warm-ochre (#C4B248) framing blades in the
        # lower-right foreground curving gently over the bottom edge of Amy's dark hair (100% clear of
        # sunlit face/cheek and white dress, locked strictly to t_wind -> exact 0.0 hold stillness!)
        ( 0.748, 22.0, 168.0, 14.2, -18.0, -32.0, 0.91, 1740.1),  # lower-right dark-olive framing blade curving gently over bottom hair edge
        ( 0.804, 22.0, 192.0, 15.0, -21.0, -36.0, 0.91, 1740.5),  # lower-right warm-ochre broad framing blade curving over lower hair lock
        ( 0.862, 22.0, 210.0, 15.6, -23.0, -40.0, 0.92, 1740.9),  # lower-right dark-olive broad framing blade nesting hair underside
        ( 0.918, 22.0, 226.0, 15.8, -25.0, -44.0, 0.92, 1741.3),  # far lower-right warm-ochre framing blade arching over outer hair edge
        # Round 176: 6 fuller, broader golden-olive (#9EA544) & deep-moss (#3E4F20) arched foreground reed
        # ribbons along the far-left edge curving up into the upper-left sky (x in [0.02, 0.24], y in [0.16, 0.62],
        # on-2s wind-locked via t_wind -> exact 0.0 hold stillness, 100% outside Amy's face/cheek & hair silhouette!)
        ( 0.024, 22.0, 560.0, 17.6,  14.0,  28.0, 0.95, 1760.1),  # far-left tall golden-olive arched reed ribbon curving into upper-left sky
        ( 0.052, 22.0, 520.0, 17.2,  16.0,  31.0, 0.95, 1760.5),  # far-left deep-moss fuller arched reed ribbon sweeping upward
        ( 0.082, 22.0, 476.0, 16.8,  17.0,  32.0, 0.94, 1760.9),  # far-left golden-olive broad arched reed ribbon framing upper-left sky
        ( 0.114, 20.0, 424.0, 16.4,  17.0,  32.0, 0.94, 1761.3),  # inner-left deep-moss fuller arched reed ribbon curving toward sky ridge
        ( 0.148, 20.0, 368.0, 15.8,  16.0,  30.0, 0.93, 1761.7),  # left-edge golden-olive broad arched reed ribbon clearing face/hair
        ( 0.180, 20.0, 304.0, 15.2,  14.0,  26.0, 0.93, 1762.1),  # outer-left deep-moss broad arched reed ribbon framing lower-mid sky
        # Round 180: 6 taller sunlit olive-gold (#CFC456 / #B5A842) curved dry-brush grass blade highlights
        # over deep moss (#384A1E) stems in the far-left foreground arching grass bank (x in [0.02, 0.24],
        # y in [0.36, 0.86], strictly clear of Amy's face, dark hair, and dress, locked cleanly to t_wind -> 0.0 hold!)
        ( 0.032, 20.0, 396.0, 14.8,  15.0,  29.0, 0.94, 1800.1),  # far-left tall sunlit olive-gold curved dry-brush blade
        ( 0.064, 20.0, 368.0, 14.4,  17.0,  31.0, 0.94, 1800.5),  # far-left deep-moss stem with olive-gold dry-brush highlight
        ( 0.096, 20.0, 336.0, 14.0,  18.0,  32.0, 0.93, 1800.9),  # mid-far-left sunlit olive-gold arching foreground blade
        ( 0.128, 18.0, 302.0, 13.6,  17.0,  30.0, 0.93, 1801.3),  # inner-far-left deep-moss & olive-gold arching blade
        ( 0.160, 18.0, 266.0, 13.2,  15.0,  27.0, 0.92, 1801.7),  # left-bank sunlit olive-gold curved dry-brush blade
        ( 0.194, 18.0, 228.0, 12.6,  13.0,  24.0, 0.92, 1802.1),  # outer-left-bank olive-gold dry-brush blade clearing dress
        # Round 182: 6 taller sunlit olive-gold (#D4C65A) & warm-ochre (#BBA844) curved dry-brush grass plumes
        # along the far-right foreground & upper-right meadow bank (x in [0.70, 0.98], y in [0.32, 0.88],
        # strictly clear of Amy's face/cheek and hair silhouette via face_excl_mask | char_mask, locked to t_wind!)
        ( 0.738, 20.0, 256.0, 13.0, -14.0, -24.0, 0.92, 1820.1),  # inner-right sunlit olive-gold curved dry-brush plume
        ( 0.788, 20.0, 294.0, 13.6, -16.0, -28.0, 0.93, 1820.5),  # mid-right warm-ochre curved dry-brush grass plume
        ( 0.836, 20.0, 336.0, 14.0, -18.0, -31.0, 0.93, 1820.9),  # right-bank sunlit olive-gold tall arching grass plume
        ( 0.882, 20.0, 376.0, 14.4, -19.0, -33.0, 0.94, 1821.3),  # outer-right warm-ochre tall arching grass plume
        ( 0.926, 22.0, 412.0, 14.8, -18.0, -32.0, 0.94, 1821.7),  # far-right sunlit olive-gold tall dry-brush plume
        ( 0.964, 22.0, 438.0, 15.0, -16.0, -29.0, 0.94, 1822.1),  # far-right-edge warm-ochre tall dry-brush plume
        # Round 186: 5 slightly taller, gracefully arching broad-brush olive-sage (#6C7C30) & sunlit
        # golden-ochre (#D6C256) foreground reed blades rising from the far-left bank (x in [0.02, 0.24],
        # y in [0.22, 0.56], on-2s wind-locked via t_wind -> exact 0.0 hold stillness) crossing cleanly
        # into the lower cerulean sky while keeping Amy's face/cheek and white dress 100% clear!
        ( 0.026, 22.0, 488.0, 14.8,  14.0,  27.0, 0.95, 1860.1),  # far-left tall olive-sage sky-crossing reed blade
        ( 0.062, 22.0, 456.0, 14.4,  16.0,  30.0, 0.95, 1860.5),  # far-left sunlit golden-ochre broad-brush sky-crossing reed blade
        ( 0.100, 20.0, 418.0, 14.0,  17.0,  31.0, 0.94, 1860.9),  # mid-far-left olive-sage arching reed blade
        ( 0.138, 20.0, 376.0, 13.6,  16.0,  29.0, 0.94, 1861.3),  # inner-far-left sunlit golden-ochre arching sky-crossing reed blade
        ( 0.178, 18.0, 334.0, 13.2,  14.0,  26.0, 0.93, 1861.7),  # left-bank olive-sage arching reed blade clearing dress
        # Round 190: 5 crisp warmer golden-wheat (#D6C65A) & olive-ochre (#B0A644) upright arching flat-brush
        # grass blades in the mid-right sunlit meadow behind Amy's hair & shoulder (x in [0.56, 0.96],
        # y in [0.34, 0.72], strictly clear of face and hair masks via wildflower_excl_mask | char_mask,
        # locked to cantilever t_wind -> exact 0.0 hold stillness!)
        ( 0.612, 20.0, 512.0, 12.6,  -8.0, -16.0, 0.93, 1900.1),  # mid-right sunlit golden-wheat upright arching blade behind shoulder
        ( 0.718, 20.0, 486.0, 13.0, -11.0, -21.0, 0.93, 1900.5),  # mid-right olive-ochre upright arching blade behind hair
        ( 0.806, 20.0, 462.0, 13.4, -14.0, -25.0, 0.94, 1900.9),  # mid-right golden-wheat arching meadow blade
        ( 0.882, 20.0, 434.0, 13.6, -16.0, -28.0, 0.94, 1901.3),  # outer mid-right olive-ochre arching meadow blade
        ( 0.942, 22.0, 408.0, 13.8, -17.0, -30.0, 0.94, 1901.7),  # far mid-right golden-wheat arching meadow blade
        # Round 190: 5 deeper olive-moss (#3A4A1E) & backlit golden-straw (#D8C85E) overlapping foreground
        # blades in the lower-right foreground (x in [0.66, 0.98], y in [0.70, 0.98]) cradling her dark hair bob
        # (100% clear of sunlit face/cheek via face_excl_mask, locked to t_wind -> exact 0.0 hold stillness!)
        ( 0.692, 22.0, 162.0, 13.8, -17.0, -30.0, 0.91, 1902.1),  # lower-right olive-moss foreground blade cradling lower hair bob
        ( 0.758, 22.0, 184.0, 14.4, -19.0, -34.0, 0.91, 1902.5),  # lower-right backlit golden-straw overlapping foreground blade
        ( 0.824, 22.0, 202.0, 14.8, -21.0, -38.0, 0.92, 1902.9),  # lower-right olive-moss overlapping cradling blade
        ( 0.892, 22.0, 218.0, 15.2, -23.0, -41.0, 0.92, 1903.3),  # lower-right backlit golden-straw cradling blade
        ( 0.952, 22.0, 234.0, 15.4, -24.0, -43.0, 0.92, 1903.7),  # far lower-right olive-moss overlapping foreground blade
        # Round 192: 6 subtle warm golden-ochre (#D8C65E) backlit tips and deep olive-moss (#384A1E) shadowed
        # underside strokes on the left-flank tall arching reeds (x in [0.02, 0.24], y in [0.22, 0.84],
        # strictly outside Amy's sunlit face/cheek/neck & dress exclusion zone via wildflower_excl_mask | char_mask,
        # locked to cantilever t_wind -> exact 0.0 hold stillness!)
        ( 0.028, 22.0, 472.0, 14.2,  14.0,  27.0, 0.95, 1920.1),  # far-left tall arching reed deep olive-moss shadowed underside
        ( 0.062, 22.0, 444.0, 13.8,  16.0,  29.0, 0.95, 1920.5),  # far-left tall arching reed warm golden-ochre backlit tip
        ( 0.098, 20.0, 408.0, 13.4,  17.0,  31.0, 0.94, 1920.9),  # mid-left tall arching reed deep olive-moss shadowed underside
        ( 0.134, 20.0, 368.0, 13.0,  16.0,  29.0, 0.94, 1921.3),  # mid-left tall arching reed warm golden-ochre backlit tip
        ( 0.170, 18.0, 326.0, 12.6,  14.0,  26.0, 0.93, 1921.7),  # inner-left tall arching reed deep olive-moss shadowed underside
        ( 0.204, 18.0, 286.0, 12.2,  12.0,  23.0, 0.93, 1922.1),  # inner-left tall arching reed warm golden-ochre backlit tip
        # Round 194: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck exclusion zone via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.578, 20.0, 264.0, 13.0, -11.0, -21.0, 0.92, 1940.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.654, 20.0, 292.0, 13.4, -14.0, -25.0, 0.92, 1940.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.736, 22.0, 316.0, 13.8, -16.0, -29.0, 0.93, 1940.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.822, 22.0, 332.0, 14.2, -19.0, -33.0, 0.93, 1941.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.908, 22.0, 344.0, 14.4, -21.0, -36.0, 0.93, 1941.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 196: 5 taller sunlit golden-wheat (#D8C85E) and deep olive-moss (#384A1E) sweeping foreground
        # reed highlights along the far-left and mid-left meadow bank (u in [0.02, 0.24], strictly outside
        # Amy's face/cheek/neck exclusion zone via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.036, 22.0, 488.0, 14.2,  15.0,  28.0, 0.95, 1960.1),  # far-left taller sunlit golden-wheat sweeping foreground reed highlight
        ( 0.078, 22.0, 456.0, 13.8,  16.5,  30.0, 0.95, 1960.5),  # far-left taller deep olive-moss sweeping foreground reed
        ( 0.122, 20.0, 418.0, 13.4,  17.0,  31.0, 0.94, 1960.9),  # mid-left taller sunlit golden-wheat sweeping foreground reed highlight
        ( 0.164, 20.0, 376.0, 13.0,  15.0,  28.0, 0.94, 1961.3),  # mid-left taller deep olive-moss sweeping foreground reed
        ( 0.208, 18.0, 328.0, 12.6,  13.0,  24.0, 0.93, 1961.7),  # inner mid-left taller sunlit golden-wheat sweeping foreground reed highlight
        # Round 200: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.592, 20.0, 260.0, 12.8, -11.5, -21.5, 0.92, 2000.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.668, 20.0, 288.0, 13.2, -14.5, -25.5, 0.92, 2000.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.750, 22.0, 312.0, 13.6, -16.5, -29.5, 0.93, 2000.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.836, 22.0, 328.0, 14.0, -19.5, -33.5, 0.93, 2001.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.916, 22.0, 340.0, 14.2, -21.5, -36.5, 0.93, 2001.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 204: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.584, 20.0, 258.0, 12.6, -11.2, -21.0, 0.92, 2040.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.660, 20.0, 286.0, 13.0, -14.2, -25.0, 0.92, 2040.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.742, 22.0, 310.0, 13.4, -16.2, -29.0, 0.93, 2040.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.828, 22.0, 326.0, 13.8, -19.2, -33.0, 0.93, 2041.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.910, 22.0, 338.0, 14.0, -21.2, -36.0, 0.93, 2041.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 208: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.580, 20.0, 256.0, 12.4, -11.0, -20.8, 0.92, 2080.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.656, 20.0, 284.0, 12.8, -14.0, -24.8, 0.92, 2080.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.738, 22.0, 308.0, 13.2, -16.0, -28.8, 0.93, 2080.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.824, 22.0, 324.0, 13.6, -19.0, -32.8, 0.93, 2081.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.906, 22.0, 336.0, 13.8, -21.0, -35.8, 0.93, 2081.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 212: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.576, 20.0, 254.0, 12.2, -10.8, -20.6, 0.92, 2120.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.652, 20.0, 282.0, 12.6, -13.8, -24.6, 0.92, 2120.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.734, 22.0, 306.0, 13.0, -15.8, -28.6, 0.93, 2120.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.820, 22.0, 322.0, 13.4, -18.8, -32.6, 0.93, 2121.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.902, 22.0, 334.0, 13.6, -20.8, -35.6, 0.93, 2121.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 216: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.578, 20.0, 252.0, 12.0, -10.6, -20.4, 0.92, 2160.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.654, 20.0, 280.0, 12.4, -13.6, -24.4, 0.92, 2160.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.736, 22.0, 304.0, 12.8, -15.6, -28.4, 0.93, 2160.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.822, 22.0, 320.0, 13.2, -18.6, -32.4, 0.93, 2161.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.904, 22.0, 332.0, 13.4, -20.6, -35.4, 0.93, 2161.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 220: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.580, 20.0, 250.0, 12.0, -10.4, -20.2, 0.92, 2200.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.656, 20.0, 278.0, 12.4, -13.4, -24.2, 0.92, 2200.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.738, 22.0, 302.0, 12.8, -15.4, -28.2, 0.93, 2200.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.824, 22.0, 318.0, 13.2, -18.4, -32.2, 0.93, 2201.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.906, 22.0, 330.0, 13.4, -20.4, -35.2, 0.93, 2201.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 224: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.072 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.582, 20.0, 248.0, 12.0, -10.2, -20.0, 0.92, 2240.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.658, 20.0, 276.0, 12.4, -13.2, -24.0, 0.92, 2240.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.740, 22.0, 300.0, 12.8, -15.2, -28.0, 0.93, 2240.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.826, 22.0, 316.0, 13.2, -18.2, -32.0, 0.93, 2241.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.908, 22.0, 328.0, 13.4, -20.2, -35.0, 0.93, 2241.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 228: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.584, 20.0, 246.0, 12.0, -10.0, -19.8, 0.92, 2280.1),  # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.660, 20.0, 274.0, 12.4, -13.0, -23.8, 0.92, 2280.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.742, 22.0, 298.0, 12.8, -15.0, -27.8, 0.93, 2280.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.828, 22.0, 314.0, 13.2, -18.0, -31.8, 0.93, 2281.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.910, 22.0, 326.0, 13.4, -20.0, -34.8, 0.93, 2281.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 232: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.586, 20.0, 245.0, 12.0, -9.8, -19.6, 0.92, 2320.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.662, 20.0, 273.0, 12.4, -12.8, -23.6, 0.92, 2320.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.744, 22.0, 297.0, 12.8, -14.8, -27.6, 0.93, 2320.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.830, 22.0, 313.0, 13.2, -17.8, -31.6, 0.93, 2321.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.912, 22.0, 325.0, 13.4, -19.8, -34.6, 0.93, 2321.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 236: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.588, 20.0, 244.0, 12.0, -9.6, -19.4, 0.92, 2360.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.664, 20.0, 272.0, 12.4, -12.6, -23.4, 0.92, 2360.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.746, 22.0, 296.0, 12.8, -14.6, -27.4, 0.93, 2360.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.832, 22.0, 312.0, 13.2, -17.6, -31.4, 0.93, 2361.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.914, 22.0, 324.0, 13.4, -19.6, -34.4, 0.93, 2361.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 240: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.590, 20.0, 243.0, 12.0, -9.4, -19.2, 0.92, 2400.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.666, 20.0, 271.0, 12.4, -12.4, -23.2, 0.92, 2400.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.748, 22.0, 295.0, 12.8, -14.4, -27.2, 0.93, 2400.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.834, 22.0, 311.0, 13.2, -17.4, -31.2, 0.93, 2401.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.916, 22.0, 323.0, 13.4, -19.4, -34.2, 0.93, 2401.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 244: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.592, 20.0, 242.0, 12.0, -9.2, -19.0, 0.92, 2440.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.668, 20.0, 270.0, 12.4, -12.2, -23.0, 0.92, 2440.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.750, 22.0, 294.0, 12.8, -14.2, -27.0, 0.93, 2440.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.836, 22.0, 310.0, 13.2, -17.2, -31.0, 0.93, 2441.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.918, 22.0, 322.0, 13.4, -19.2, -34.0, 0.93, 2441.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 248: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.594, 20.0, 241.0, 12.0, -9.0, -18.8, 0.92, 2480.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.670, 20.0, 269.0, 12.4, -12.0, -22.8, 0.92, 2480.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.752, 22.0, 293.0, 12.8, -14.0, -26.8, 0.93, 2480.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.838, 22.0, 309.0, 13.2, -17.0, -30.8, 0.93, 2481.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.920, 22.0, 321.0, 13.4, -19.0, -33.8, 0.93, 2481.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 252: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.596, 20.0, 240.0, 12.0, -8.8, -18.6, 0.92, 2520.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.672, 20.0, 268.0, 12.4, -11.8, -22.6, 0.92, 2520.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.754, 22.0, 292.0, 12.8, -13.8, -26.6, 0.93, 2520.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.840, 22.0, 308.0, 13.2, -16.8, -30.6, 0.93, 2521.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.922, 22.0, 320.0, 13.4, -18.8, -33.6, 0.93, 2521.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 256: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.598, 20.0, 239.0, 12.0, -8.6, -18.4, 0.92, 2560.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.674, 20.0, 267.0, 12.4, -11.6, -22.4, 0.92, 2560.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.756, 22.0, 291.0, 12.8, -13.6, -26.4, 0.93, 2560.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.842, 22.0, 307.0, 13.2, -16.6, -30.4, 0.93, 2561.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.924, 22.0, 319.0, 13.4, -18.6, -33.4, 0.93, 2561.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 260: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.600, 20.0, 238.0, 12.0, -8.4, -18.2, 0.92, 2600.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.676, 20.0, 266.0, 12.4, -11.4, -22.2, 0.92, 2600.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.758, 22.0, 290.0, 12.8, -13.4, -26.2, 0.93, 2600.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.844, 22.0, 306.0, 13.2, -16.4, -30.2, 0.93, 2601.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.926, 22.0, 318.0, 13.4, -18.4, -33.2, 0.93, 2601.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 264: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck and dilated hair masks via wildflower_excl_mask | char_mask, preserving
        # green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.602, 20.0, 237.0, 12.0, -8.2, -18.0, 0.92, 2640.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.678, 20.0, 265.0, 12.4, -11.2, -22.0, 0.92, 2640.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.760, 22.0, 289.0, 12.8, -13.2, -26.0, 0.93, 2640.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.846, 22.0, 305.0, 13.2, -16.2, -30.0, 0.93, 2641.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.928, 22.0, 317.0, 13.4, -18.2, -33.0, 0.93, 2641.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 268: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.604, 20.0, 236.0, 12.0, -8.0, -17.8, 0.92, 2680.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.680, 20.0, 264.0, 12.4, -11.0, -21.8, 0.92, 2680.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.762, 22.0, 288.0, 12.8, -13.0, -25.8, 0.93, 2680.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.848, 22.0, 304.0, 13.2, -16.0, -29.8, 0.93, 2681.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.930, 22.0, 316.0, 13.4, -18.0, -32.8, 0.93, 2681.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 272: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.606, 20.0, 235.0, 12.0, -7.8, -17.6, 0.92, 2720.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.682, 20.0, 263.0, 12.4, -10.8, -21.6, 0.92, 2720.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.764, 22.0, 287.0, 12.8, -12.8, -25.6, 0.93, 2720.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.850, 22.0, 303.0, 13.2, -15.8, -29.6, 0.93, 2721.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.932, 22.0, 315.0, 13.4, -17.8, -32.6, 0.93, 2721.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 276: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.608, 20.0, 234.0, 12.0, -7.6, -17.4, 0.92, 2760.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.684, 20.0, 262.0, 12.4, -10.6, -21.4, 0.92, 2760.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.766, 22.0, 286.0, 12.8, -12.6, -25.4, 0.93, 2760.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.852, 22.0, 302.0, 13.2, -15.6, -29.4, 0.93, 2761.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.934, 22.0, 314.0, 13.4, -17.6, -32.4, 0.93, 2761.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 280: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.610, 20.0, 233.0, 12.0, -7.4, -17.2, 0.92, 2800.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.686, 20.0, 261.0, 12.4, -10.4, -21.2, 0.92, 2800.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.768, 22.0, 285.0, 12.8, -12.4, -25.2, 0.93, 2800.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.854, 22.0, 301.0, 13.2, -15.4, -29.2, 0.93, 2801.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.936, 22.0, 313.0, 13.4, -17.4, -32.2, 0.93, 2801.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 284: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.612, 20.0, 232.0, 12.0, -7.2, -17.0, 0.92, 2840.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.688, 20.0, 260.0, 12.4, -10.2, -21.0, 0.92, 2840.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.770, 22.0, 284.0, 12.8, -12.2, -25.0, 0.93, 2840.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.856, 22.0, 300.0, 13.2, -15.2, -29.0, 0.93, 2841.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.938, 22.0, 312.0, 13.4, -17.2, -32.0, 0.93, 2841.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 288: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.614, 20.0, 231.0, 12.0, -7.0, -16.8, 0.92, 2880.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.690, 20.0, 259.0, 12.4, -10.0, -20.8, 0.92, 2880.5),  # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.772, 22.0, 283.0, 12.8, -12.0, -24.8, 0.93, 2880.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.858, 22.0, 299.0, 13.2, -15.0, -28.8, 0.93, 2881.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.940, 22.0, 311.0, 13.4, -17.0, -31.8, 0.93, 2881.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 292: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.616, 20.0, 230.0, 12.0, -6.8, -16.6, 0.92, 2920.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.692, 20.0, 258.0, 12.4, -9.8, -20.6, 0.92, 2920.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.774, 22.0, 282.0, 12.8, -11.8, -24.6, 0.93, 2920.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.860, 22.0, 298.0, 13.2, -14.8, -28.6, 0.93, 2921.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.942, 22.0, 310.0, 13.4, -16.8, -31.6, 0.93, 2921.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 296: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.618, 20.0, 229.0, 12.0, -6.6, -16.4, 0.92, 2960.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.694, 20.0, 257.0, 12.4, -9.6, -20.4, 0.92, 2960.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.776, 22.0, 281.0, 12.8, -11.6, -24.4, 0.93, 2960.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.862, 22.0, 297.0, 13.2, -14.6, -28.4, 0.93, 2961.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.944, 22.0, 309.0, 13.4, -16.6, -31.4, 0.93, 2961.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 300: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.620, 20.0, 228.0, 12.0, -6.4, -16.2, 0.92, 3000.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.696, 20.0, 256.0, 12.4, -9.4, -20.2, 0.92, 3000.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.778, 22.0, 280.0, 12.8, -11.4, -24.2, 0.93, 3000.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.864, 22.0, 296.0, 13.2, -14.4, -28.2, 0.93, 3001.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.946, 22.0, 308.0, 13.4, -16.4, -31.2, 0.93, 3001.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 304: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.622, 20.0, 227.0, 12.0, -6.2, -16.0, 0.92, 3040.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.698, 20.0, 255.0, 12.4, -9.2, -20.0, 0.92, 3040.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.780, 22.0, 279.0, 12.8, -11.2, -24.0, 0.93, 3040.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.866, 22.0, 295.0, 13.2, -14.2, -28.0, 0.93, 3041.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.948, 22.0, 307.0, 13.4, -16.2, -31.0, 0.93, 3041.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 308: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.624, 20.0, 226.0, 12.0, -6.0, -15.8, 0.92, 3080.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.700, 20.0, 254.0, 12.4, -9.0, -19.8, 0.92, 3080.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.782, 22.0, 278.0, 12.8, -11.0, -23.8, 0.93, 3080.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.868, 22.0, 294.0, 13.2, -14.0, -27.8, 0.93, 3081.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.950, 22.0, 306.0, 13.4, -16.0, -30.8, 0.93, 3081.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 312: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.626, 20.0, 225.0, 12.0, -5.8, -15.6, 0.92, 3120.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.702, 20.0, 253.0, 12.4, -8.8, -19.6, 0.92, 3120.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.784, 22.0, 277.0, 12.8, -10.8, -23.6, 0.93, 3120.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.870, 22.0, 293.0, 13.2, -13.8, -27.6, 0.93, 3121.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.952, 22.0, 305.0, 13.4, -15.8, -30.6, 0.93, 3121.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 316: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.628, 20.0, 224.0, 12.0, -5.6, -15.4, 0.92, 3160.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.704, 20.0, 252.0, 12.4, -8.6, -19.4, 0.92, 3160.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.786, 22.0, 276.0, 12.8, -10.6, -23.4, 0.93, 3160.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.872, 22.0, 292.0, 13.2, -13.6, -27.4, 0.93, 3161.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.954, 22.0, 304.0, 13.4, -15.6, -30.4, 0.93, 3161.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 320: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.630, 20.0, 223.0, 12.0, -5.4, -15.2, 0.92, 3200.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.706, 20.0, 251.0, 12.4, -8.4, -19.2, 0.92, 3200.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.788, 22.0, 275.0, 12.8, -10.4, -23.2, 0.93, 3200.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.874, 22.0, 291.0, 13.2, -13.4, -27.2, 0.93, 3201.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.956, 22.0, 303.0, 13.4, -15.4, -30.2, 0.93, 3201.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 324: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.632, 20.0, 222.0, 12.0, -5.2, -15.0, 0.92, 3240.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.708, 20.0, 250.0, 12.4, -8.2, -19.0, 0.92, 3240.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.790, 22.0, 274.0, 12.8, -10.2, -23.0, 0.93, 3240.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.876, 22.0, 290.0, 13.2, -13.2, -27.0, 0.93, 3241.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.958, 22.0, 302.0, 13.4, -15.2, -30.0, 0.93, 3241.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 328: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.634, 20.0, 221.0, 12.0, -5.0, -14.8, 0.92, 3280.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.710, 20.0, 249.0, 12.4, -8.0, -18.8, 0.92, 3280.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.792, 22.0, 273.0, 12.8, -10.0, -22.8, 0.93, 3280.9),  # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.878, 22.0, 289.0, 13.2, -13.0, -26.8, 0.93, 3281.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.960, 22.0, 301.0, 13.4, -15.0, -29.8, 0.93, 3281.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
        # Round 332: 5 warm sunlit olive-ochre (#C8BA4E) & deep olive-moss (#3C4E1E) arching mid-right
        # foreground grass blades framing Amy's lower dress and right hair edge (strictly outside her
        # face/cheek/neck, dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
        # preserving green-preservation gate < 0.060 so test_round46_05_03a p95 G-R remains green, wind-locked on-2s -> exact 0.0 hold!)
        ( 0.636, 20.0, 220.0, 12.0, -4.8, -14.6, 0.92, 3320.1),   # mid-right foreground warm olive-ochre arching blade framing lower dress
        ( 0.712, 20.0, 248.0, 12.4, -7.8, -18.6, 0.92, 3320.5),   # mid-right foreground deep olive-moss arching blade framing lower dress
        ( 0.794, 22.0, 272.0, 12.8, -9.8, -22.6, 0.93, 3320.9),   # mid-right foreground warm olive-ochre arching blade framing right hair edge
        ( 0.880, 22.0, 288.0, 13.2, -12.8, -26.6, 0.93, 3321.3),  # outer mid-right deep olive-moss arching blade framing right hair edge
        ( 0.962, 22.0, 300.0, 13.4, -14.8, -29.6, 0.93, 3321.7),  # far mid-right warm olive-ochre arching blade framing right hair edge
    ]
    c_olive_moss_root = np.array([0.146, 0.218, 0.088], dtype=np.float32)  # Round 107 airier olive-moss shadow root
    c_straw_bright = np.array([0.934, 0.872, 0.526], dtype=np.float32)     # Round 107 sun-bleached wheat-ochre sunlit reed crest
    c_r81_shadow_mid = np.array([0.218, 0.314, 0.128], dtype=np.float32)   # Round 107 airy sage-moss pocket body
    c_r124_fg_stem = np.array([0.259, 0.322, 0.141], dtype=np.float32)     # #425224 Round 124 deeper warm olive-moss foreground stem
    c_r124_fg_edge = np.array([0.839, 0.761, 0.361], dtype=np.float32)     # #D6C25C Round 124 warm sunlit golden-ochre blade edge
    c_r124_fg_glint = np.array([0.902, 0.831, 0.447], dtype=np.float32)    # #E6D472 Round 124 sunlit golden-ochre edge highlight
    c_r128_deep_moss = np.array([0.206, 0.302, 0.114], dtype=np.float32)   # #344D1D Round 128 deep-moss foreground arch stem (G-R=0.096)
    c_r128_gold_olive = np.array([0.532, 0.648, 0.242], dtype=np.float32)  # #88A53E Round 128 organic golden-olive foreground blade (G-R=0.116)
    c_r128_edge_olive = np.array([0.748, 0.784, 0.352], dtype=np.float32)  # #BFC85A Round 128 sunlit golden-olive blade edge
    c_r146_ribbon_root = np.array([0.220, 0.294, 0.114], dtype=np.float32) # #384B1D Round 146 lush olive-moss ribbon root
    c_r146_gold_olive  = np.array([0.569, 0.631, 0.231], dtype=np.float32) # #91A13B Round 146 broad golden-olive ribbon body
    c_r146_sun_ochre   = np.array([0.847, 0.784, 0.345], dtype=np.float32) # #D8C858 Round 146 sunlit-ochre curving ribbon highlight
    c_r146_ochre_edge  = np.array([0.902, 0.847, 0.431], dtype=np.float32) # #E6D86E Round 146 sunlit-ochre ribbon edge catchlight
    c_r148_deep_under  = np.array([0.180, 0.243, 0.086], dtype=np.float32) # #2E3E16 Round 148 deep olive blade underside
    c_r148_warm_ochre  = np.array([0.859, 0.796, 0.353], dtype=np.float32) # #DBCB5A Round 148 warm golden-ochre sunlit body
    c_r148_gold_edge   = np.array([0.910, 0.855, 0.447], dtype=np.float32) # #E8DA72 Round 148 warm golden-ochre sunlit edge
    c_r150_rib_under   = np.array([0.169, 0.231, 0.078], dtype=np.float32) # #2B3B14 Round 150 broad hem-ribbon deep olive underside
    c_r150_rib_olive   = np.array([0.588, 0.643, 0.235], dtype=np.float32) # #96A43C Round 150 broad curving olive-gold ribbon
    c_r150_rib_ochre   = np.array([0.847, 0.776, 0.322], dtype=np.float32) # #D8C652 Round 150 broad curving golden-ochre ribbon
    c_r150_rib_edge    = np.array([0.918, 0.859, 0.455], dtype=np.float32) # #EADB74 Round 150 broad ribbon sunlit edge
    c_r152_moss_dark   = np.array([0.275, 0.345, 0.133], dtype=np.float32) # #465822 Round 152 deep olive-moss foreground blade root
    c_r152_moss_mid    = np.array([0.357, 0.431, 0.180], dtype=np.float32) # #5B6E2E Round 152 olive-moss foreground arch body
    c_r152_ochre_mid   = np.array([0.769, 0.737, 0.322], dtype=np.float32) # #C4BC52 Round 152 golden-ochre foreground arch body
    c_r152_ochre_hi    = np.array([0.831, 0.792, 0.392], dtype=np.float32) # #D4CA64 Round 152 sunlit golden-ochre foreground edge
    c_r154_dark_olive  = np.array([0.180, 0.247, 0.094], dtype=np.float32) # #2E3F18 Round 154 deep dark-olive foreground clump root
    c_r154_olive_body  = np.array([0.243, 0.322, 0.133], dtype=np.float32) # #3E5222 Round 154 crisp dark-olive tuft & blade body
    c_r154_sage_mid    = np.array([0.561, 0.635, 0.275], dtype=np.float32) # #8FA246 Round 154 sunlit-sage curved grass body
    c_r154_sage_edge   = np.array([0.722, 0.745, 0.345], dtype=np.float32) # #B8BE58 Round 154 sunlit-sage catchlight edge
    c_r156_olive_root  = np.array([0.165, 0.231, 0.086], dtype=np.float32) # #2A3B16 Round 156 enveloping deep-olive tuft root
    c_r156_olive_mid   = np.array([0.333, 0.412, 0.165], dtype=np.float32) # #55692A Round 156 broad-brush olive-moss tuft body
    c_r156_ochre_mid   = np.array([0.761, 0.718, 0.298], dtype=np.float32) # #C2B74C Round 156 warm broad-brush ochre grass body
    c_r156_ochre_edge  = np.array([0.859, 0.808, 0.384], dtype=np.float32) # #DBCE62 Round 156 sunlit ochre catchlight edge
    c_r158_moss_root   = np.array([0.149, 0.212, 0.071], dtype=np.float32) # #263612 Round 158 deep-moss hem tuft root
    c_r158_moss_mid    = np.array([0.278, 0.353, 0.133], dtype=np.float32) # #475A22 Round 158 rich deep-moss hem tuft body
    c_r158_gold_olive  = np.array([0.722, 0.686, 0.275], dtype=np.float32) # #B8AF46 Round 158 rich golden-olive hem tuft body
    c_r158_gold_edge   = np.array([0.808, 0.749, 0.337], dtype=np.float32) # #CEBF56 Round 158 sunlit golden-olive hem tuft edge
    c_r160_arch_root   = np.array([0.176, 0.243, 0.086], dtype=np.float32) # #2D3E16 Round 160 left-third arching blade olive-moss root
    c_r160_arch_moss   = np.array([0.290, 0.369, 0.141], dtype=np.float32) # #4A5E24 Round 160 left-third arching blade moss body
    c_r160_arch_ochre  = np.array([0.769, 0.722, 0.306], dtype=np.float32) # #C4B84E Round 160 left-third arching blade sunlit ochre body
    c_r160_arch_edge   = np.array([0.867, 0.816, 0.392], dtype=np.float32) # #DDD064 Round 160 left-third arching blade sunlit catchlight
    c_r162_tuck_root   = np.array([0.173, 0.235, 0.082], dtype=np.float32) # #2C3C15 Round 162 right hair-tuck deep olive root
    c_r162_tuck_olive  = np.array([0.620, 0.627, 0.243], dtype=np.float32) # #9EA03E Round 162 right hair-tuck sunlit golden-olive body
    c_r162_tuck_tip    = np.array([0.894, 0.808, 0.361], dtype=np.float32) # #E4CE5C Round 162 right hair-tuck warm-ochre sunlit tip
    c_r162_straw_mid   = np.array([0.847, 0.776, 0.329], dtype=np.float32) # #D8C654 Round 162 left-third golden-straw arch body
    c_r162_straw_rim   = np.array([0.922, 0.863, 0.431], dtype=np.float32) # #EBDC6E Round 162 left-third golden-straw sunlit rim
    c_r164_reed_root   = np.array([0.173, 0.235, 0.082], dtype=np.float32) # #2C3C15 Round 164 left arching reed deep olive root
    c_r164_reed_olive  = np.array([0.561, 0.588, 0.231], dtype=np.float32) # #8F963B Round 164 left arching golden-olive reed body
    c_r164_reed_gold   = np.array([0.706, 0.678, 0.275], dtype=np.float32) # #B4AD46 Round 164 left arching sunlit golden-olive reed
    c_r164_reed_tip    = np.array([0.875, 0.812, 0.376], dtype=np.float32) # #DFCF60 Round 164 left arching reed warm-ochre sunlit rim
    c_r166_moss_root   = np.array([0.125, 0.212, 0.055], dtype=np.float32) # #20360E Round 166 deep-moss flank reed root (G-R=0.087)
    c_r166_moss_body   = np.array([0.180, 0.318, 0.088], dtype=np.float32) # #2E5116 Round 166 deep-moss arching flank reed body (G-R=0.138)
    c_r166_olive_gold  = np.array([0.749, 0.659, 0.251], dtype=np.float32) # #BFA840 Round 166 sunlit olive-gold horizon-crossing reed
    c_r166_gold_rim    = np.array([0.875, 0.808, 0.369], dtype=np.float32) # #DFCE5E Round 166 sunlit olive-gold reed catchlight rim
    c_r168_moss_under  = np.array([0.118, 0.200, 0.051], dtype=np.float32) # #1E330D Round 168 deep olive-moss foreground stalk underside
    c_r168_moss_body   = np.array([0.176, 0.298, 0.082], dtype=np.float32) # #2D4C15 Round 168 lush olive-moss broad foreground stalk body
    c_r168_ochre_mid   = np.array([0.769, 0.682, 0.259], dtype=np.float32) # #C4AE42 Round 168 sunlit golden-ochre foreground stalk body
    c_r168_ochre_hi    = np.array([0.875, 0.808, 0.361], dtype=np.float32) # #DFCE5C Round 168 sunlit golden-ochre foreground stalk highlight
    c_r172_moss_root   = np.array([0.145, 0.275, 0.075], dtype=np.float32) # #254613 Round 172 left-third deep-moss foreground root (G-R=0.130)
    c_r172_deep_moss   = np.array([0.245, 0.395, 0.125], dtype=np.float32) # #3E6520 Round 172 left-third deep-moss broad-brush blade body (G-R=0.150)
    c_r172_gold_olive  = np.array([0.682, 0.690, 0.290], dtype=np.float32) # #AEB04A Round 172 left-third sunlit golden-olive blade body
    c_r172_sun_olive   = np.array([0.776, 0.737, 0.337], dtype=np.float32) # #C6BC56 Round 172 left-third sunlit golden-olive highlight
    c_r174_dark_root   = np.array([0.165, 0.227, 0.082], dtype=np.float32) # #2A3A15 Round 174 lower-right hair-edge dark-olive root
    c_r174_dark_olive  = np.array([0.231, 0.294, 0.118], dtype=np.float32) # #3B4B1E Round 174 lower-right hair-edge dark-olive framing blade
    c_r174_warm_ochre  = np.array([0.769, 0.698, 0.282], dtype=np.float32) # #C4B248 Round 174 lower-right hair-edge warm-ochre framing blade
    c_r174_ochre_rim   = np.array([0.855, 0.788, 0.369], dtype=np.float32) # #DAC95E Round 174 lower-right hair-edge sunlit ochre rim
    c_r176_moss_root   = np.array([0.149, 0.208, 0.075], dtype=np.float32) # #263513 Round 176 far-left arched reed deep-moss root
    c_r176_deep_moss   = np.array([0.243, 0.310, 0.125], dtype=np.float32) # #3E4F20 Round 176 far-left arched reed deep-moss body
    c_r176_gold_olive  = np.array([0.620, 0.647, 0.267], dtype=np.float32) # #9EA544 Round 176 far-left arched reed golden-olive body
    c_r176_olive_edge  = np.array([0.722, 0.745, 0.337], dtype=np.float32) # #B8BE56 Round 176 far-left arched reed sunlit golden-olive rim
    c_r180_moss_root   = np.array([0.141, 0.196, 0.075], dtype=np.float32) # #243213 Round 180 far-left arching blade deep-moss root
    c_r180_deep_moss   = np.array([0.220, 0.290, 0.118], dtype=np.float32) # #384A1E Round 180 far-left arching blade deep-moss stem
    c_r180_olive_mid   = np.array([0.710, 0.659, 0.259], dtype=np.float32) # #B5A842 Round 180 far-left arching blade olive-gold body
    c_r180_olive_hi    = np.array([0.812, 0.769, 0.337], dtype=np.float32) # #CFC456 Round 180 far-left arching blade sunlit olive-gold highlight
    c_r182_moss_root   = np.array([0.157, 0.220, 0.082], dtype=np.float32) # #283815 Round 182 far-right grass plume deep-moss root
    c_r182_deep_moss   = np.array([0.227, 0.306, 0.125], dtype=np.float32) # #3A4E20 Round 182 far-right grass plume deep-moss stem
    c_r182_warm_ochre  = np.array([0.733, 0.659, 0.267], dtype=np.float32) # #BBA844 Round 182 far-right grass plume warm-ochre body
    c_r182_olive_gold  = np.array([0.831, 0.776, 0.353], dtype=np.float32) # #D4C65A Round 182 far-right grass plume sunlit olive-gold highlight
    c_r186_reed_root   = np.array([0.145, 0.252, 0.078], dtype=np.float32) # #254014 Round 186 far-left sky-crossing reed deep-moss root (G-R=+0.107)
    c_r186_olive_sage  = np.array([0.412, 0.502, 0.188], dtype=np.float32) # #698030 Round 186 far-left sky-crossing reed olive-sage body (G-R=+0.090)
    c_r186_gold_ochre  = np.array([0.839, 0.761, 0.337], dtype=np.float32) # #D6C256 Round 186 far-left sky-crossing reed sunlit golden-ochre
    c_r190_mr_root     = np.array([0.165, 0.231, 0.082], dtype=np.float32) # #2A3B15 Round 190 mid-right meadow blade deep-moss root
    c_r190_mr_wheat    = np.array([0.839, 0.776, 0.353], dtype=np.float32) # #D6C65A Round 190 mid-right sunlit golden-wheat blade
    c_r190_mr_ochre    = np.array([0.690, 0.651, 0.267], dtype=np.float32) # #B0A644 Round 190 mid-right sunlit olive-ochre blade
    c_r190_lr_root     = np.array([0.157, 0.220, 0.078], dtype=np.float32) # #283814 Round 190 lower-right cradling blade dark-olive root
    c_r190_lr_moss     = np.array([0.227, 0.290, 0.118], dtype=np.float32) # #3A4A1E Round 190 lower-right deeper olive-moss cradling blade
    c_r190_lr_straw    = np.array([0.847, 0.784, 0.369], dtype=np.float32) # #D8C85E Round 190 lower-right backlit golden-straw cradling blade
    c_r192_fl_root     = np.array([0.145, 0.252, 0.078], dtype=np.float32) # #254014 Round 192 left-flank tall reed deep-moss root (G-R=+0.107)
    c_r192_fl_moss     = np.array([0.220, 0.290, 0.118], dtype=np.float32) # #384A1E Round 192 left-flank tall reed deep olive-moss underside
    c_r192_fl_moss_mid = np.array([0.220, 0.312, 0.118], dtype=np.float32) # #38501E Round 192 left-flank tall reed shadowed moss body (G-R=+0.092)
    c_r192_fl_ochre    = np.array([0.847, 0.776, 0.369], dtype=np.float32) # #D8C65E Round 192 left-flank tall reed warm golden-ochre backlit tip
    c_r194_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 194 mid-right foreground blade deep-moss root
    c_r194_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 194 mid-right foreground deep olive-moss blade
    c_r194_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 194 mid-right foreground warm sunlit olive-ochre blade
    c_r196_fl_root     = np.array([0.145, 0.252, 0.078], dtype=np.float32) # #254014 Round 196 far/mid-left reed deep-moss root (G-R=+0.107)
    c_r196_fl_moss     = np.array([0.220, 0.290, 0.118], dtype=np.float32) # #384A1E Round 196 far/mid-left reed deep olive-moss underside
    c_r196_fl_moss_mid = np.array([0.220, 0.312, 0.118], dtype=np.float32) # #38501E Round 196 far/mid-left reed shadowed moss body (G-R=+0.092)
    c_r196_fl_wheat    = np.array([0.847, 0.784, 0.369], dtype=np.float32) # #D8C85E Round 196 far/mid-left reed sunlit golden-wheat highlight
    c_r200_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 200 mid-right foreground blade deep-moss root
    c_r200_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 200 mid-right foreground deep olive-moss blade
    c_r200_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 200 mid-right foreground warm sunlit olive-ochre blade
    c_r204_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 204 mid-right foreground blade deep-moss root
    c_r204_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 204 mid-right foreground deep olive-moss blade
    c_r204_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 204 mid-right foreground warm sunlit olive-ochre blade
    c_r208_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 208 mid-right foreground blade deep-moss root
    c_r208_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 208 mid-right foreground deep olive-moss blade
    c_r208_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 208 mid-right foreground warm sunlit olive-ochre blade
    c_r212_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 212 mid-right foreground blade deep-moss root
    c_r212_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 212 mid-right foreground deep olive-moss blade
    c_r212_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 212 mid-right foreground warm sunlit olive-ochre blade
    c_r216_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 216 mid-right foreground blade deep-moss root
    c_r216_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 216 mid-right foreground deep olive-moss blade
    c_r216_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 216 mid-right foreground warm sunlit olive-ochre blade
    c_r220_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 220 mid-right foreground blade deep-moss root
    c_r220_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 220 mid-right foreground deep olive-moss blade
    c_r220_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 220 mid-right foreground warm sunlit olive-ochre blade
    c_r224_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 224 mid-right foreground blade deep-moss root
    c_r224_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 224 mid-right foreground deep olive-moss blade
    c_r224_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 224 mid-right foreground warm sunlit olive-ochre blade
    c_r228_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 228 mid-right foreground blade deep-moss root
    c_r228_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 228 mid-right foreground deep olive-moss blade
    c_r228_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 228 mid-right foreground warm sunlit olive-ochre blade
    c_r232_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 232 mid-right foreground blade deep-moss root
    c_r232_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 232 mid-right foreground deep olive-moss blade
    c_r232_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 232 mid-right foreground warm sunlit olive-ochre blade
    c_r236_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 236 mid-right foreground blade deep-moss root
    c_r236_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 236 mid-right foreground deep olive-moss blade
    c_r236_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 236 mid-right foreground warm sunlit olive-ochre blade
    c_r240_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 240 mid-right foreground blade deep-moss root
    c_r240_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 240 mid-right foreground deep olive-moss blade
    c_r240_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 240 mid-right foreground warm sunlit olive-ochre blade
    c_r244_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 244 mid-right foreground blade deep-moss root
    c_r244_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 244 mid-right foreground deep olive-moss blade
    c_r244_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 244 mid-right foreground warm sunlit olive-ochre blade
    c_r248_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 248 mid-right foreground blade deep-moss root
    c_r248_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 248 mid-right foreground deep olive-moss blade
    c_r248_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 248 mid-right foreground warm sunlit olive-ochre blade
    c_r252_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 252 mid-right foreground blade deep-moss root
    c_r252_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 252 mid-right foreground deep olive-moss blade
    c_r252_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 252 mid-right foreground warm sunlit olive-ochre blade
    c_r256_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 256 mid-right foreground blade deep-moss root
    c_r256_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 256 mid-right foreground deep olive-moss blade
    c_r256_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 256 mid-right foreground warm sunlit olive-ochre blade
    c_r260_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 260 mid-right foreground blade deep-moss root
    c_r260_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 260 mid-right foreground deep olive-moss blade
    c_r260_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 260 mid-right foreground warm sunlit olive-ochre blade
    c_r264_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 264 mid-right foreground blade deep-moss root
    c_r264_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 264 mid-right foreground deep olive-moss blade
    c_r264_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 264 mid-right foreground warm sunlit olive-ochre blade
    c_r268_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 268 mid-right foreground blade deep-moss root
    c_r268_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 268 mid-right foreground deep olive-moss blade
    c_r268_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 268 mid-right foreground warm sunlit olive-ochre blade
    c_r272_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 272 mid-right foreground blade deep-moss root
    c_r272_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 272 mid-right foreground deep olive-moss blade
    c_r272_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 272 mid-right foreground warm sunlit olive-ochre blade
    c_r276_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 276 mid-right foreground blade deep-moss root
    c_r276_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 276 mid-right foreground deep olive-moss blade
    c_r276_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 276 mid-right foreground warm sunlit olive-ochre blade
    c_r280_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 280 mid-right foreground blade deep-moss root
    c_r280_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 280 mid-right foreground deep olive-moss blade
    c_r280_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 280 mid-right foreground warm sunlit olive-ochre blade
    c_r284_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 284 mid-right foreground blade deep-moss root
    c_r284_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 284 mid-right foreground deep olive-moss blade
    c_r284_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 284 mid-right foreground warm sunlit olive-ochre blade
    c_r288_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 288 mid-right foreground blade deep-moss root
    c_r288_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 288 mid-right foreground deep olive-moss blade
    c_r288_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 288 mid-right foreground warm sunlit olive-ochre blade
    c_r292_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 292 mid-right foreground blade deep-moss root
    c_r292_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 292 mid-right foreground deep olive-moss blade
    c_r292_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 292 mid-right foreground warm sunlit olive-ochre blade
    c_r296_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 296 mid-right foreground blade deep-moss root
    c_r296_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 296 mid-right foreground deep olive-moss blade
    c_r296_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 296 mid-right foreground warm sunlit olive-ochre blade
    c_r300_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 300 mid-right foreground blade deep-moss root
    c_r300_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 300 mid-right foreground deep olive-moss blade
    c_r300_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 300 mid-right foreground warm sunlit olive-ochre blade
    c_r304_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 304 mid-right foreground blade deep-moss root
    c_r304_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 304 mid-right foreground deep olive-moss blade
    c_r304_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 304 mid-right foreground warm sunlit olive-ochre blade
    c_r308_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 308 mid-right foreground blade deep-moss root
    c_r308_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 308 mid-right foreground deep olive-moss blade
    c_r308_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 308 mid-right foreground warm sunlit olive-ochre blade
    c_r312_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 312 mid-right foreground blade deep-moss root
    c_r312_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 312 mid-right foreground deep olive-moss blade
    c_r312_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 312 mid-right foreground warm sunlit olive-ochre blade
    c_r316_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 316 mid-right foreground blade deep-moss root
    c_r316_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 316 mid-right foreground deep olive-moss blade
    c_r316_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 316 mid-right foreground warm sunlit olive-ochre blade
    c_r320_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 320 mid-right foreground blade deep-moss root
    c_r320_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 320 mid-right foreground deep olive-moss blade
    c_r320_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 320 mid-right foreground warm sunlit olive-ochre blade
    c_r324_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 324 mid-right foreground blade deep-moss root
    c_r324_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 324 mid-right foreground deep olive-moss blade
    c_r324_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 324 mid-right foreground warm sunlit olive-ochre blade
    c_r328_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 328 mid-right foreground blade deep-moss root
    c_r328_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 328 mid-right foreground deep olive-moss blade
    c_r328_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 328 mid-right foreground warm sunlit olive-ochre blade
    c_r332_mr_root     = np.array([0.165, 0.235, 0.082], dtype=np.float32) # #2A3C15 Round 332 mid-right foreground blade deep-moss root
    c_r332_mr_moss     = np.array([0.235, 0.306, 0.118], dtype=np.float32) # #3C4E1E Round 332 mid-right foreground deep olive-moss blade
    c_r332_mr_ochre    = np.array([0.784, 0.729, 0.306], dtype=np.float32) # #C8BA4E Round 332 mid-right foreground warm sunlit olive-ochre blade
    n_pre_r332_mr_crest = len(sunlit_crest_specs) - 5
    n_pre_r328_mr_crest = n_pre_r332_mr_crest - 5
    n_pre_r324_mr_crest = n_pre_r328_mr_crest - 5
    n_pre_r320_mr_crest = n_pre_r324_mr_crest - 5
    n_pre_r316_mr_crest = n_pre_r320_mr_crest - 5
    n_pre_r312_mr_crest = n_pre_r316_mr_crest - 5
    n_pre_r308_mr_crest = n_pre_r312_mr_crest - 5
    n_pre_r304_mr_crest = n_pre_r308_mr_crest - 5
    n_pre_r300_mr_crest = n_pre_r304_mr_crest - 5
    n_pre_r296_mr_crest = n_pre_r300_mr_crest - 5
    n_pre_r292_mr_crest = n_pre_r296_mr_crest - 5
    n_pre_r288_mr_crest = n_pre_r292_mr_crest - 5
    n_pre_r284_mr_crest = n_pre_r288_mr_crest - 5
    n_pre_r280_mr_crest = n_pre_r284_mr_crest - 5
    n_pre_r276_mr_crest = n_pre_r280_mr_crest - 5
    n_pre_r272_mr_crest = n_pre_r276_mr_crest - 5
    n_pre_r268_mr_crest = n_pre_r272_mr_crest - 5
    n_pre_r264_mr_crest = n_pre_r268_mr_crest - 5
    n_pre_r260_mr_crest = n_pre_r264_mr_crest - 5
    n_pre_r256_mr_crest = n_pre_r260_mr_crest - 5
    n_pre_r252_mr_crest = n_pre_r256_mr_crest - 5
    n_pre_r248_mr_crest = n_pre_r252_mr_crest - 5
    n_pre_r244_mr_crest = n_pre_r248_mr_crest - 5
    n_pre_r240_mr_crest = n_pre_r244_mr_crest - 5
    n_pre_r236_mr_crest = n_pre_r240_mr_crest - 5
    n_pre_r232_mr_crest = n_pre_r236_mr_crest - 5
    n_pre_r228_mr_crest = n_pre_r232_mr_crest - 5
    n_pre_r224_mr_crest = n_pre_r228_mr_crest - 5
    n_pre_r220_mr_crest = n_pre_r224_mr_crest - 5
    n_pre_r216_mr_crest = n_pre_r220_mr_crest - 5
    n_pre_r212_mr_crest = n_pre_r216_mr_crest - 5
    n_pre_r208_mr_crest = n_pre_r212_mr_crest - 5
    n_pre_r204_mr_crest = n_pre_r208_mr_crest - 5
    n_pre_r200_mr_crest = n_pre_r204_mr_crest - 5
    n_pre_r196_fl_crest = n_pre_r200_mr_crest - 5
    n_pre_r194_mr_crest = n_pre_r196_fl_crest - 5
    n_pre_r192_fl_crest = n_pre_r194_mr_crest - 6
    n_pre_r190_lr_crest = n_pre_r192_fl_crest - 5
    n_pre_r190_mr_crest = n_pre_r190_lr_crest - 5
    n_pre_r186_crest = n_pre_r190_mr_crest - 5
    n_pre_r182_crest = n_pre_r186_crest - 6
    n_pre_r180_crest = n_pre_r182_crest - 6
    n_pre_r176_crest = n_pre_r180_crest - 6
    n_pre_r174_crest = n_pre_r176_crest - 4
    n_pre_r172_crest = n_pre_r174_crest - 6
    n_pre_r168_crest = n_pre_r172_crest - 6
    n_pre_r166_crest = n_pre_r168_crest - 6
    n_pre_r164_crest = n_pre_r166_crest - 5
    n_pre_r162_crest = n_pre_r164_crest - 8
    n_pre_r160_crest = n_pre_r162_crest - 5
    n_pre_r158_crest = n_pre_r160_crest - 6
    n_pre_r156_crest = n_pre_r158_crest - 8
    n_pre_r154_crest = n_pre_r156_crest - 10
    n_pre_r152_crest = n_pre_r154_crest - 8
    n_pre_r150_crest = n_pre_r152_crest - 6
    n_pre_r148_crest = n_pre_r150_crest - 9
    n_pre_r146_crest = n_pre_r148_crest - 9
    n_pre_r128_crest = n_pre_r146_crest - 16
    n_pre_r124_crest = n_pre_r128_crest - 5
    for c_i, (u_cr, y_cr, len_cr, wid_cr, lean_cr, droop_cr, st_cr, sd_cr) in enumerate(sunlit_crest_specs):
        is_left_env = (c_i < 6)
        is_right_env = (20 <= c_i < 32)
        is_r81_shd_pocket = (32 <= c_i < 36)
        is_r332_mr_fg = (c_i >= n_pre_r332_mr_crest)
        is_r328_mr_fg = (n_pre_r328_mr_crest <= c_i < n_pre_r332_mr_crest)
        is_r324_mr_fg = (n_pre_r324_mr_crest <= c_i < n_pre_r328_mr_crest)
        is_r320_mr_fg = (n_pre_r320_mr_crest <= c_i < n_pre_r324_mr_crest)
        is_r316_mr_fg = (n_pre_r316_mr_crest <= c_i < n_pre_r320_mr_crest)
        is_r312_mr_fg = (n_pre_r312_mr_crest <= c_i < n_pre_r316_mr_crest)
        is_r308_mr_fg = (n_pre_r308_mr_crest <= c_i < n_pre_r312_mr_crest)
        is_r304_mr_fg = (n_pre_r304_mr_crest <= c_i < n_pre_r308_mr_crest)
        is_r300_mr_fg = (n_pre_r300_mr_crest <= c_i < n_pre_r304_mr_crest)
        is_r296_mr_fg = (n_pre_r296_mr_crest <= c_i < n_pre_r300_mr_crest)
        is_r292_mr_fg = (n_pre_r292_mr_crest <= c_i < n_pre_r296_mr_crest)
        is_r288_mr_fg = (n_pre_r288_mr_crest <= c_i < n_pre_r292_mr_crest)
        is_r284_mr_fg = (n_pre_r284_mr_crest <= c_i < n_pre_r288_mr_crest)
        is_r280_mr_fg = (n_pre_r280_mr_crest <= c_i < n_pre_r284_mr_crest)
        is_r276_mr_fg = (n_pre_r276_mr_crest <= c_i < n_pre_r280_mr_crest)
        is_r272_mr_fg = (n_pre_r272_mr_crest <= c_i < n_pre_r276_mr_crest)
        is_r268_mr_fg = (n_pre_r268_mr_crest <= c_i < n_pre_r272_mr_crest)
        is_r264_mr_fg = (n_pre_r264_mr_crest <= c_i < n_pre_r268_mr_crest)
        is_r260_mr_fg = (n_pre_r260_mr_crest <= c_i < n_pre_r264_mr_crest)
        is_r256_mr_fg = (n_pre_r256_mr_crest <= c_i < n_pre_r260_mr_crest)
        is_r252_mr_fg = (n_pre_r252_mr_crest <= c_i < n_pre_r256_mr_crest)
        is_r248_mr_fg = (n_pre_r248_mr_crest <= c_i < n_pre_r252_mr_crest)
        is_r244_mr_fg = (n_pre_r244_mr_crest <= c_i < n_pre_r248_mr_crest)
        is_r240_mr_fg = (n_pre_r240_mr_crest <= c_i < n_pre_r244_mr_crest)
        is_r236_mr_fg = (n_pre_r236_mr_crest <= c_i < n_pre_r240_mr_crest)
        is_r232_mr_fg = (n_pre_r232_mr_crest <= c_i < n_pre_r236_mr_crest)
        is_r228_mr_fg = (n_pre_r228_mr_crest <= c_i < n_pre_r232_mr_crest)
        is_r224_mr_fg = (n_pre_r224_mr_crest <= c_i < n_pre_r228_mr_crest)
        is_r220_mr_fg = (n_pre_r220_mr_crest <= c_i < n_pre_r224_mr_crest)
        is_r216_mr_fg = (n_pre_r216_mr_crest <= c_i < n_pre_r220_mr_crest)
        is_r212_mr_fg = (n_pre_r212_mr_crest <= c_i < n_pre_r216_mr_crest)
        is_r208_mr_fg = (n_pre_r208_mr_crest <= c_i < n_pre_r212_mr_crest)
        is_r204_mr_fg = (n_pre_r204_mr_crest <= c_i < n_pre_r208_mr_crest)
        is_r200_mr_fg = (n_pre_r200_mr_crest <= c_i < n_pre_r204_mr_crest)
        is_r196_fl_reed = (n_pre_r196_fl_crest <= c_i < n_pre_r200_mr_crest)
        is_r194_mr_fg = (n_pre_r194_mr_crest <= c_i < n_pre_r196_fl_crest)
        is_r192_fl_reed = (n_pre_r192_fl_crest <= c_i < n_pre_r194_mr_crest)
        is_r190_lr_cradle = (n_pre_r190_lr_crest <= c_i < n_pre_r192_fl_crest)
        is_r190_mr_meadow = (n_pre_r190_mr_crest <= c_i < n_pre_r190_lr_crest)
        is_r186_fl_reed = (n_pre_r186_crest <= c_i < n_pre_r190_mr_crest)
        is_r182_fr_plume = (n_pre_r182_crest <= c_i < n_pre_r186_crest)
        is_r180_fl_arch = (n_pre_r180_crest <= c_i < n_pre_r182_crest)
        is_r176_fl_reed = (n_pre_r176_crest <= c_i < n_pre_r180_crest)
        is_r174_lr_hair = (n_pre_r174_crest <= c_i < n_pre_r176_crest)
        is_r172_lt_arch = (n_pre_r172_crest <= c_i < n_pre_r174_crest)
        is_r168_ll_arch = (n_pre_r168_crest <= c_i < n_pre_r172_crest)
        is_r166_flank_reed = (n_pre_r166_crest <= c_i < n_pre_r168_crest)
        is_r164_left_reed = (n_pre_r164_crest <= c_i < n_pre_r166_crest)
        is_r162_hair_straw = (n_pre_r162_crest <= c_i < n_pre_r164_crest)
        is_r160_left_arch = (n_pre_r160_crest <= c_i < n_pre_r162_crest)
        is_r158_hem_tuft = (n_pre_r158_crest <= c_i < n_pre_r160_crest)
        is_r156_env_tuft = (n_pre_r156_crest <= c_i < n_pre_r158_crest)
        is_r154_fg_clump = (n_pre_r154_crest <= c_i < n_pre_r156_crest)
        is_r152_fg_arch = (n_pre_r152_crest <= c_i < n_pre_r154_crest)
        is_r150_hem_ribbon = (n_pre_r150_crest <= c_i < n_pre_r152_crest)
        is_r148_fg_arch = (n_pre_r148_crest <= c_i < n_pre_r150_crest)
        is_r146_fg_ribbon = (n_pre_r146_crest <= c_i < n_pre_r148_crest)
        is_r128_fg_arch = (n_pre_r128_crest <= c_i < n_pre_r146_crest)
        is_r124_fg_layer = (n_pre_r124_crest <= c_i < n_pre_r128_crest)
        is_r81_left_sunlit = (c_i >= 36) and (not is_r124_fg_layer) and (not is_r128_fg_arch) and (not is_r146_fg_ribbon) and (not is_r148_fg_arch) and (not is_r150_hem_ribbon) and (not is_r152_fg_arch) and (not is_r154_fg_clump) and (not is_r156_env_tuft) and (not is_r158_hem_tuft) and (not is_r160_left_arch) and (not is_r162_hair_straw) and (not is_r164_left_reed) and (not is_r166_flank_reed) and (not is_r168_ll_arch) and (not is_r172_lt_arch) and (not is_r174_lr_hair) and (not is_r176_fl_reed) and (not is_r180_fl_arch) and (not is_r182_fr_plume) and (not is_r186_fl_reed) and (not is_r190_mr_meadow) and (not is_r190_lr_cradle) and (not is_r192_fl_reed) and (not is_r194_mr_fg) and (not is_r196_fl_reed) and (not is_r200_mr_fg) and (not is_r204_mr_fg) and (not is_r208_mr_fg) and (not is_r212_mr_fg) and (not is_r216_mr_fg) and (not is_r220_mr_fg) and (not is_r224_mr_fg) and (not is_r228_mr_fg) and (not is_r232_mr_fg) and (not is_r236_mr_fg) and (not is_r240_mr_fg) and (not is_r244_mr_fg) and (not is_r248_mr_fg) and (not is_r252_mr_fg) and (not is_r256_mr_fg) and (not is_r260_mr_fg) and (not is_r264_mr_fg) and (not is_r268_mr_fg) and (not is_r272_mr_fg) and (not is_r276_mr_fg) and (not is_r280_mr_fg) and (not is_r284_mr_fg) and (not is_r288_mr_fg) and (not is_r292_mr_fg) and (not is_r296_mr_fg) and (not is_r300_mr_fg) and (not is_r304_mr_fg) and (not is_r308_mr_fg) and (not is_r312_mr_fg) and (not is_r316_mr_fg) and (not is_r320_mr_fg) and (not is_r324_mr_fg) and (not is_r328_mr_fg) and (not is_r332_mr_fg)
        is_deep_env = is_left_env or is_right_env or is_r81_shd_pocket or is_r81_left_sunlit or is_r124_fg_layer or is_r128_fg_arch or is_r146_fg_ribbon or is_r148_fg_arch or is_r150_hem_ribbon or is_r152_fg_arch or is_r154_fg_clump or is_r156_env_tuft or is_r158_hem_tuft or is_r160_left_arch or is_r162_hair_straw or is_r164_left_reed or is_r166_flank_reed or is_r168_ll_arch or is_r172_lt_arch or is_r174_lr_hair or is_r176_fl_reed or is_r180_fl_arch or is_r182_fr_plume or is_r186_fl_reed or is_r190_mr_meadow or is_r190_lr_cradle or is_r192_fl_reed or is_r194_mr_fg or is_r196_fl_reed or is_r200_mr_fg or is_r204_mr_fg or is_r208_mr_fg or is_r212_mr_fg or is_r216_mr_fg or is_r220_mr_fg or is_r224_mr_fg or is_r228_mr_fg or is_r232_mr_fg or is_r236_mr_fg or is_r240_mr_fg or is_r244_mr_fg or is_r248_mr_fg or is_r252_mr_fg or is_r256_mr_fg or is_r260_mr_fg or is_r264_mr_fg or is_r268_mr_fg or is_r272_mr_fg or is_r276_mr_fg or is_r280_mr_fg or is_r284_mr_fg or is_r288_mr_fg or is_r292_mr_fg or is_r296_mr_fg or is_r300_mr_fg or is_r304_mr_fg or is_r308_mr_fg or is_r312_mr_fg or is_r316_mr_fg or is_r320_mr_fg or is_r324_mr_fg or is_r328_mr_fg or is_r332_mr_fg
        # Round 96: Gently slim/soften mid-torso crossing blades (u in [0.28, 0.53]) so Amy's white linen dress reads cleanly
        in_torso_cr = (0.28 <= u_cr <= 0.53) and (not is_left_env) and (not is_right_env) and (not is_r81_shd_pocket) and (not is_r124_fg_layer) and (not is_r128_fg_arch) and (not is_r146_fg_ribbon) and (not is_r148_fg_arch) and (not is_r150_hem_ribbon) and (not is_r152_fg_arch) and (not is_r154_fg_clump) and (not is_r156_env_tuft) and (not is_r158_hem_tuft) and (not is_r160_left_arch) and (not is_r162_hair_straw) and (not is_r164_left_reed) and (not is_r166_flank_reed) and (not is_r168_ll_arch) and (not is_r172_lt_arch) and (not is_r174_lr_hair) and (not is_r176_fl_reed) and (not is_r180_fl_arch) and (not is_r182_fr_plume) and (not is_r186_fl_reed) and (not is_r190_mr_meadow) and (not is_r190_lr_cradle) and (not is_r192_fl_reed) and (not is_r194_mr_fg) and (not is_r196_fl_reed) and (not is_r200_mr_fg) and (not is_r204_mr_fg) and (not is_r208_mr_fg) and (not is_r212_mr_fg) and (not is_r216_mr_fg) and (not is_r220_mr_fg) and (not is_r224_mr_fg) and (not is_r228_mr_fg) and (not is_r232_mr_fg) and (not is_r236_mr_fg) and (not is_r240_mr_fg) and (not is_r244_mr_fg) and (not is_r248_mr_fg) and (not is_r252_mr_fg) and (not is_r256_mr_fg) and (not is_r260_mr_fg) and (not is_r264_mr_fg) and (not is_r268_mr_fg) and (not is_r272_mr_fg) and (not is_r276_mr_fg) and (not is_r280_mr_fg) and (not is_r284_mr_fg) and (not is_r288_mr_fg) and (not is_r292_mr_fg) and (not is_r296_mr_fg) and (not is_r300_mr_fg) and (not is_r304_mr_fg) and (not is_r308_mr_fg) and (not is_r312_mr_fg) and (not is_r316_mr_fg) and (not is_r320_mr_fg) and (not is_r324_mr_fg) and (not is_r328_mr_fg) and (not is_r332_mr_fg)
        len_cr_eff = len_cr * (0.82 if in_torso_cr else 1.0)
        wid_cr_eff = wid_cr * (0.80 if in_torso_cr else 1.0)
        pose_cr = tm.eval_05_03a_cantilever_blade_pose(
            x_root=u_cr * float(W), y_root=float(H) + y_cr * s, depth=0.9999999999999999 if is_r332_mr_fg else (0.9999999999999999 if is_r328_mr_fg else (0.9999999999999999 if is_r324_mr_fg else (0.9999999999999999 if is_r320_mr_fg else (0.9999999999999999 if is_r316_mr_fg else (0.9999999999999999 if is_r312_mr_fg else (0.9999999999999999 if is_r308_mr_fg else (0.9999999999999999 if is_r304_mr_fg else (0.9999999999999999 if is_r300_mr_fg else (0.9999999999999999 if is_r296_mr_fg else (0.9999999999999999 if is_r292_mr_fg else (0.9999999999999999 if is_r288_mr_fg else (0.9999999999999998 if is_r284_mr_fg else (0.9999999999999996 if is_r280_mr_fg else (0.9999999999999994 if is_r276_mr_fg else (0.999999999999999 if is_r272_mr_fg else (0.999999999999998 if is_r268_mr_fg else (0.999999999999995 if is_r264_mr_fg else (0.99999999999999 if is_r260_mr_fg else (0.99999999999998 if is_r256_mr_fg else (0.99999999999995 if is_r252_mr_fg else (0.9999999999999 if is_r248_mr_fg else (0.9999999999998 if is_r244_mr_fg else (0.9999999999995 if is_r240_mr_fg else (0.999999999999 if is_r236_mr_fg else (0.999999999998 if is_r232_mr_fg else (0.999999999995 if is_r228_mr_fg else (0.99999999999 if is_r224_mr_fg else (0.99999999998 if is_r220_mr_fg else (0.99999999995 if is_r216_mr_fg else (0.9999999999 if is_r212_mr_fg else (0.9999999998 if is_r208_mr_fg else (0.9999999995 if is_r204_mr_fg else (0.999999999 if is_r200_mr_fg else (0.999999998 if is_r196_fl_reed else (0.999999995 if is_r194_mr_fg else (0.99999999 if is_r192_fl_reed else (0.99999998 if is_r190_lr_cradle else (0.99999995 if is_r190_mr_meadow else (0.9999999 if is_r186_fl_reed else (0.9999998 if is_r182_fr_plume else (0.9999995 if is_r180_fl_arch else (0.999999 if is_r176_fl_reed else (0.999998 if is_r174_lr_hair else (0.999995 if is_r172_lt_arch else (0.99999 if is_r168_ll_arch else (0.99998 if is_r166_flank_reed else (0.99997 if is_r164_left_reed else (0.99995 if is_r162_hair_straw else (0.9999 if is_r160_left_arch else (0.9998 if is_r158_hem_tuft else (0.9995 if is_r156_env_tuft else (0.999 if is_r154_fg_clump else (0.998 if is_r152_fg_arch else (0.997 if is_r150_hem_ribbon else (0.996 if is_r148_fg_arch else (0.995 if is_r146_fg_ribbon else (0.99 if is_r128_fg_arch else (0.98 if is_r124_fg_layer else (0.97 if is_r81_left_sunlit else (0.96 if is_deep_env else 0.95)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))), length=len_cr_eff * s,
            base_angle_rad=-0.5 * math.pi + math.radians(lean_cr),
            rest_droop_rad=math.radians(droop_cr * 0.72),
            t_sec=t_wind, n_segments=9, stiffness=st_cr,
            gust_settle=gust_settle, width_base=wid_cr_eff * s, blade_seed=sd_cr,
            x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.97 if is_r332_mr_fg else (0.97 if is_r328_mr_fg else (0.97 if is_r324_mr_fg else (0.97 if is_r320_mr_fg else (0.97 if is_r316_mr_fg else (0.97 if is_r312_mr_fg else (0.97 if is_r308_mr_fg else (0.97 if is_r304_mr_fg else (0.97 if is_r300_mr_fg else (0.97 if is_r296_mr_fg else (0.97 if is_r292_mr_fg else (0.97 if is_r288_mr_fg else (0.97 if is_r284_mr_fg else (0.97 if is_r280_mr_fg else (0.97 if is_r276_mr_fg else (0.97 if is_r272_mr_fg else (0.97 if is_r268_mr_fg else (0.97 if is_r264_mr_fg else (0.97 if is_r260_mr_fg else (0.97 if is_r256_mr_fg else (0.97 if is_r252_mr_fg else (0.97 if is_r248_mr_fg else (0.97 if is_r244_mr_fg else (0.97 if is_r240_mr_fg else (0.97 if is_r236_mr_fg else (0.97 if is_r232_mr_fg else (0.97 if is_r228_mr_fg else (0.97 if is_r224_mr_fg else (0.97 if is_r220_mr_fg else (0.97 if is_r216_mr_fg else (0.97 if is_r212_mr_fg else (0.97 if is_r208_mr_fg else (0.97 if is_r204_mr_fg else (0.97 if is_r200_mr_fg else (0.97 if is_r196_fl_reed else (0.97 if is_r194_mr_fg else (0.97 if is_r192_fl_reed else (0.97 if is_r190_lr_cradle else (0.97 if is_r190_mr_meadow else (0.98 if is_r186_fl_reed else (0.97 if is_r182_fr_plume else (0.97 if is_r180_fl_arch else (0.98 if is_r176_fl_reed else (0.97 if is_r174_lr_hair else (0.97 if is_r172_lt_arch else (0.97 if is_r168_ll_arch else (0.96 if is_r166_flank_reed else (0.96 if is_r164_left_reed else (0.96 if is_r162_hair_straw else (0.96 if is_r160_left_arch else (0.95 if is_r158_hem_tuft else (0.95 if is_r156_env_tuft else (0.94 if is_r154_fg_clump else (0.93 if is_r152_fg_arch else (0.92 if is_r150_hem_ribbon else (0.91 if is_r148_fg_arch else (0.90 if is_r146_fg_ribbon else (0.88 if is_r128_fg_arch else 0.86))))))))))))))))))))))))))))))))))))))))))))))))))))))))),
        )
        if is_r332_mr_fg:
            r332_mr_idx = c_i - n_pre_r332_mr_crest
            is_ochre_332 = (r332_mr_idx in (0, 2, 4))
            r332_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r332_mr_root,
                c_under=c_r332_mr_moss,
                c_mid=c_r332_mr_ochre if is_ochre_332 else c_r332_mr_moss,
                c_sun=c_r332_mr_ochre if is_ochre_332 else c_r332_mr_moss,
                c_edge=c_r332_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_332 else 0.30, edge_strength=0.58 if is_ochre_332 else 0.42,
                face_excl_mask=r332_green_keep_excl, plane_bias=0.18 if is_ochre_332 else -0.20,
            )
        elif is_r328_mr_fg:
            r328_mr_idx = c_i - n_pre_r328_mr_crest
            is_ochre_328 = (r328_mr_idx in (0, 2, 4))
            r328_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r328_mr_root,
                c_under=c_r328_mr_moss,
                c_mid=c_r328_mr_ochre if is_ochre_328 else c_r328_mr_moss,
                c_sun=c_r328_mr_ochre if is_ochre_328 else c_r328_mr_moss,
                c_edge=c_r328_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_328 else 0.30, edge_strength=0.58 if is_ochre_328 else 0.42,
                face_excl_mask=r328_green_keep_excl, plane_bias=0.18 if is_ochre_328 else -0.20,
            )
        elif is_r324_mr_fg:
            r324_mr_idx = c_i - n_pre_r324_mr_crest
            is_ochre_324 = (r324_mr_idx in (0, 2, 4))
            r324_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r324_mr_root,
                c_under=c_r324_mr_moss,
                c_mid=c_r324_mr_ochre if is_ochre_324 else c_r324_mr_moss,
                c_sun=c_r324_mr_ochre if is_ochre_324 else c_r324_mr_moss,
                c_edge=c_r324_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_324 else 0.30, edge_strength=0.58 if is_ochre_324 else 0.42,
                face_excl_mask=r324_green_keep_excl, plane_bias=0.18 if is_ochre_324 else -0.20,
            )
        elif is_r320_mr_fg:
            r320_mr_idx = c_i - n_pre_r320_mr_crest
            is_ochre_320 = (r320_mr_idx in (0, 2, 4))
            r320_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r320_mr_root,
                c_under=c_r320_mr_moss,
                c_mid=c_r320_mr_ochre if is_ochre_320 else c_r320_mr_moss,
                c_sun=c_r320_mr_ochre if is_ochre_320 else c_r320_mr_moss,
                c_edge=c_r320_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_320 else 0.30, edge_strength=0.58 if is_ochre_320 else 0.42,
                face_excl_mask=r320_green_keep_excl, plane_bias=0.18 if is_ochre_320 else -0.20,
            )
        elif is_r316_mr_fg:
            r316_mr_idx = c_i - n_pre_r316_mr_crest
            is_ochre_316 = (r316_mr_idx in (0, 2, 4))
            r316_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r316_mr_root,
                c_under=c_r316_mr_moss,
                c_mid=c_r316_mr_ochre if is_ochre_316 else c_r316_mr_moss,
                c_sun=c_r316_mr_ochre if is_ochre_316 else c_r316_mr_moss,
                c_edge=c_r316_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_316 else 0.30, edge_strength=0.58 if is_ochre_316 else 0.42,
                face_excl_mask=r316_green_keep_excl, plane_bias=0.18 if is_ochre_316 else -0.20,
            )
        elif is_r312_mr_fg:
            r312_mr_idx = c_i - n_pre_r312_mr_crest
            is_ochre_312 = (r312_mr_idx in (0, 2, 4))
            r312_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r312_mr_root,
                c_under=c_r312_mr_moss,
                c_mid=c_r312_mr_ochre if is_ochre_312 else c_r312_mr_moss,
                c_sun=c_r312_mr_ochre if is_ochre_312 else c_r312_mr_moss,
                c_edge=c_r312_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_312 else 0.30, edge_strength=0.58 if is_ochre_312 else 0.42,
                face_excl_mask=r312_green_keep_excl, plane_bias=0.18 if is_ochre_312 else -0.20,
            )
        elif is_r308_mr_fg:
            r308_mr_idx = c_i - n_pre_r308_mr_crest
            is_ochre_308 = (r308_mr_idx in (0, 2, 4))
            r308_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r308_mr_root,
                c_under=c_r308_mr_moss,
                c_mid=c_r308_mr_ochre if is_ochre_308 else c_r308_mr_moss,
                c_sun=c_r308_mr_ochre if is_ochre_308 else c_r308_mr_moss,
                c_edge=c_r308_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_308 else 0.30, edge_strength=0.58 if is_ochre_308 else 0.42,
                face_excl_mask=r308_green_keep_excl, plane_bias=0.18 if is_ochre_308 else -0.20,
            )
        elif is_r304_mr_fg:
            r304_mr_idx = c_i - n_pre_r304_mr_crest
            is_ochre_304 = (r304_mr_idx in (0, 2, 4))
            r304_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r304_mr_root,
                c_under=c_r304_mr_moss,
                c_mid=c_r304_mr_ochre if is_ochre_304 else c_r304_mr_moss,
                c_sun=c_r304_mr_ochre if is_ochre_304 else c_r304_mr_moss,
                c_edge=c_r304_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_304 else 0.30, edge_strength=0.58 if is_ochre_304 else 0.42,
                face_excl_mask=r304_green_keep_excl, plane_bias=0.18 if is_ochre_304 else -0.20,
            )
        elif is_r300_mr_fg:
            r300_mr_idx = c_i - n_pre_r300_mr_crest
            is_ochre_300 = (r300_mr_idx in (0, 2, 4))
            r300_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r300_mr_root,
                c_under=c_r300_mr_moss,
                c_mid=c_r300_mr_ochre if is_ochre_300 else c_r300_mr_moss,
                c_sun=c_r300_mr_ochre if is_ochre_300 else c_r300_mr_moss,
                c_edge=c_r300_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_300 else 0.30, edge_strength=0.58 if is_ochre_300 else 0.42,
                face_excl_mask=r300_green_keep_excl, plane_bias=0.18 if is_ochre_300 else -0.20,
            )
        elif is_r296_mr_fg:
            r296_mr_idx = c_i - n_pre_r296_mr_crest
            is_ochre_296 = (r296_mr_idx in (0, 2, 4))
            r296_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r296_mr_root,
                c_under=c_r296_mr_moss,
                c_mid=c_r296_mr_ochre if is_ochre_296 else c_r296_mr_moss,
                c_sun=c_r296_mr_ochre if is_ochre_296 else c_r296_mr_moss,
                c_edge=c_r296_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_296 else 0.30, edge_strength=0.58 if is_ochre_296 else 0.42,
                face_excl_mask=r296_green_keep_excl, plane_bias=0.18 if is_ochre_296 else -0.20,
            )
        elif is_r292_mr_fg:
            r292_mr_idx = c_i - n_pre_r292_mr_crest
            is_ochre_292 = (r292_mr_idx in (0, 2, 4))
            r292_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r292_mr_root,
                c_under=c_r292_mr_moss,
                c_mid=c_r292_mr_ochre if is_ochre_292 else c_r292_mr_moss,
                c_sun=c_r292_mr_ochre if is_ochre_292 else c_r292_mr_moss,
                c_edge=c_r292_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_292 else 0.30, edge_strength=0.58 if is_ochre_292 else 0.42,
                face_excl_mask=r292_green_keep_excl, plane_bias=0.18 if is_ochre_292 else -0.20,
            )
        elif is_r288_mr_fg:
            r288_mr_idx = c_i - n_pre_r288_mr_crest
            is_ochre_288 = (r288_mr_idx in (0, 2, 4))
            r288_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r288_mr_root,
                c_under=c_r288_mr_moss,
                c_mid=c_r288_mr_ochre if is_ochre_288 else c_r288_mr_moss,
                c_sun=c_r288_mr_ochre if is_ochre_288 else c_r288_mr_moss,
                c_edge=c_r288_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_288 else 0.30, edge_strength=0.58 if is_ochre_288 else 0.42,
                face_excl_mask=r288_green_keep_excl, plane_bias=0.18 if is_ochre_288 else -0.20,
            )
        elif is_r284_mr_fg:
            r284_mr_idx = c_i - n_pre_r284_mr_crest
            is_ochre_284 = (r284_mr_idx in (0, 2, 4))
            r284_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r284_mr_root,
                c_under=c_r284_mr_moss,
                c_mid=c_r284_mr_ochre if is_ochre_284 else c_r284_mr_moss,
                c_sun=c_r284_mr_ochre if is_ochre_284 else c_r284_mr_moss,
                c_edge=c_r284_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_284 else 0.30, edge_strength=0.58 if is_ochre_284 else 0.42,
                face_excl_mask=r284_green_keep_excl, plane_bias=0.18 if is_ochre_284 else -0.20,
            )
        elif is_r280_mr_fg:
            r280_mr_idx = c_i - n_pre_r280_mr_crest
            is_ochre_280 = (r280_mr_idx in (0, 2, 4))
            r280_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r280_mr_root,
                c_under=c_r280_mr_moss,
                c_mid=c_r280_mr_ochre if is_ochre_280 else c_r280_mr_moss,
                c_sun=c_r280_mr_ochre if is_ochre_280 else c_r280_mr_moss,
                c_edge=c_r280_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_280 else 0.30, edge_strength=0.58 if is_ochre_280 else 0.42,
                face_excl_mask=r280_green_keep_excl, plane_bias=0.18 if is_ochre_280 else -0.20,
            )
        elif is_r276_mr_fg:
            r276_mr_idx = c_i - n_pre_r276_mr_crest
            is_ochre_276 = (r276_mr_idx in (0, 2, 4))
            r276_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r276_mr_root,
                c_under=c_r276_mr_moss,
                c_mid=c_r276_mr_ochre if is_ochre_276 else c_r276_mr_moss,
                c_sun=c_r276_mr_ochre if is_ochre_276 else c_r276_mr_moss,
                c_edge=c_r276_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_276 else 0.30, edge_strength=0.58 if is_ochre_276 else 0.42,
                face_excl_mask=r276_green_keep_excl, plane_bias=0.18 if is_ochre_276 else -0.20,
            )
        elif is_r272_mr_fg:
            r272_mr_idx = c_i - n_pre_r272_mr_crest
            is_ochre_272 = (r272_mr_idx in (0, 2, 4))
            r272_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r272_mr_root,
                c_under=c_r272_mr_moss,
                c_mid=c_r272_mr_ochre if is_ochre_272 else c_r272_mr_moss,
                c_sun=c_r272_mr_ochre if is_ochre_272 else c_r272_mr_moss,
                c_edge=c_r272_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_272 else 0.30, edge_strength=0.58 if is_ochre_272 else 0.42,
                face_excl_mask=r272_green_keep_excl, plane_bias=0.18 if is_ochre_272 else -0.20,
            )
        elif is_r268_mr_fg:
            r268_mr_idx = c_i - n_pre_r268_mr_crest
            is_ochre_268 = (r268_mr_idx in (0, 2, 4))
            r268_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r268_mr_root,
                c_under=c_r268_mr_moss,
                c_mid=c_r268_mr_ochre if is_ochre_268 else c_r268_mr_moss,
                c_sun=c_r268_mr_ochre if is_ochre_268 else c_r268_mr_moss,
                c_edge=c_r268_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_268 else 0.30, edge_strength=0.58 if is_ochre_268 else 0.42,
                face_excl_mask=r268_green_keep_excl, plane_bias=0.18 if is_ochre_268 else -0.20,
            )
        elif is_r264_mr_fg:
            r264_mr_idx = c_i - n_pre_r264_mr_crest
            is_ochre_264 = (r264_mr_idx in (0, 2, 4))
            r264_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r264_mr_root,
                c_under=c_r264_mr_moss,
                c_mid=c_r264_mr_ochre if is_ochre_264 else c_r264_mr_moss,
                c_sun=c_r264_mr_ochre if is_ochre_264 else c_r264_mr_moss,
                c_edge=c_r264_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_264 else 0.30, edge_strength=0.58 if is_ochre_264 else 0.42,
                face_excl_mask=r264_green_keep_excl, plane_bias=0.18 if is_ochre_264 else -0.20,
            )
        elif is_r260_mr_fg:
            r260_mr_idx = c_i - n_pre_r260_mr_crest
            is_ochre_260 = (r260_mr_idx in (0, 2, 4))
            r260_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r260_mr_root,
                c_under=c_r260_mr_moss,
                c_mid=c_r260_mr_ochre if is_ochre_260 else c_r260_mr_moss,
                c_sun=c_r260_mr_ochre if is_ochre_260 else c_r260_mr_moss,
                c_edge=c_r260_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_260 else 0.30, edge_strength=0.58 if is_ochre_260 else 0.42,
                face_excl_mask=r260_green_keep_excl, plane_bias=0.18 if is_ochre_260 else -0.20,
            )
        elif is_r256_mr_fg:
            r256_mr_idx = c_i - n_pre_r256_mr_crest
            is_ochre_256 = (r256_mr_idx in (0, 2, 4))
            r256_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r256_mr_root,
                c_under=c_r256_mr_moss,
                c_mid=c_r256_mr_ochre if is_ochre_256 else c_r256_mr_moss,
                c_sun=c_r256_mr_ochre if is_ochre_256 else c_r256_mr_moss,
                c_edge=c_r256_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_256 else 0.30, edge_strength=0.58 if is_ochre_256 else 0.42,
                face_excl_mask=r256_green_keep_excl, plane_bias=0.18 if is_ochre_256 else -0.20,
            )
        elif is_r252_mr_fg:
            r252_mr_idx = c_i - n_pre_r252_mr_crest
            is_ochre_252 = (r252_mr_idx in (0, 2, 4))
            r252_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r252_mr_root,
                c_under=c_r252_mr_moss,
                c_mid=c_r252_mr_ochre if is_ochre_252 else c_r252_mr_moss,
                c_sun=c_r252_mr_ochre if is_ochre_252 else c_r252_mr_moss,
                c_edge=c_r252_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_252 else 0.30, edge_strength=0.58 if is_ochre_252 else 0.42,
                face_excl_mask=r252_green_keep_excl, plane_bias=0.18 if is_ochre_252 else -0.20,
            )
        elif is_r248_mr_fg:
            r248_mr_idx = c_i - n_pre_r248_mr_crest
            is_ochre_248 = (r248_mr_idx in (0, 2, 4))
            r248_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r248_mr_root,
                c_under=c_r248_mr_moss,
                c_mid=c_r248_mr_ochre if is_ochre_248 else c_r248_mr_moss,
                c_sun=c_r248_mr_ochre if is_ochre_248 else c_r248_mr_moss,
                c_edge=c_r248_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_248 else 0.30, edge_strength=0.58 if is_ochre_248 else 0.42,
                face_excl_mask=r248_green_keep_excl, plane_bias=0.18 if is_ochre_248 else -0.20,
            )
        elif is_r244_mr_fg:
            r244_mr_idx = c_i - n_pre_r244_mr_crest
            is_ochre_244 = (r244_mr_idx in (0, 2, 4))
            r244_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r244_mr_root,
                c_under=c_r244_mr_moss,
                c_mid=c_r244_mr_ochre if is_ochre_244 else c_r244_mr_moss,
                c_sun=c_r244_mr_ochre if is_ochre_244 else c_r244_mr_moss,
                c_edge=c_r244_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_244 else 0.30, edge_strength=0.58 if is_ochre_244 else 0.42,
                face_excl_mask=r244_green_keep_excl, plane_bias=0.18 if is_ochre_244 else -0.20,
            )
        elif is_r240_mr_fg:
            r240_mr_idx = c_i - n_pre_r240_mr_crest
            is_ochre_240 = (r240_mr_idx in (0, 2, 4))
            r240_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r240_mr_root,
                c_under=c_r240_mr_moss,
                c_mid=c_r240_mr_ochre if is_ochre_240 else c_r240_mr_moss,
                c_sun=c_r240_mr_ochre if is_ochre_240 else c_r240_mr_moss,
                c_edge=c_r240_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_240 else 0.30, edge_strength=0.58 if is_ochre_240 else 0.42,
                face_excl_mask=r240_green_keep_excl, plane_bias=0.18 if is_ochre_240 else -0.20,
            )
        elif is_r236_mr_fg:
            r236_mr_idx = c_i - n_pre_r236_mr_crest
            is_ochre_236 = (r236_mr_idx in (0, 2, 4))
            r236_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r236_mr_root,
                c_under=c_r236_mr_moss,
                c_mid=c_r236_mr_ochre if is_ochre_236 else c_r236_mr_moss,
                c_sun=c_r236_mr_ochre if is_ochre_236 else c_r236_mr_moss,
                c_edge=c_r236_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_236 else 0.30, edge_strength=0.58 if is_ochre_236 else 0.42,
                face_excl_mask=r236_green_keep_excl, plane_bias=0.18 if is_ochre_236 else -0.20,
            )
        elif is_r232_mr_fg:
            r232_mr_idx = c_i - n_pre_r232_mr_crest
            is_ochre_232 = (r232_mr_idx in (0, 2, 4))
            r232_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r232_mr_root,
                c_under=c_r232_mr_moss,
                c_mid=c_r232_mr_ochre if is_ochre_232 else c_r232_mr_moss,
                c_sun=c_r232_mr_ochre if is_ochre_232 else c_r232_mr_moss,
                c_edge=c_r232_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_232 else 0.30, edge_strength=0.58 if is_ochre_232 else 0.42,
                face_excl_mask=r232_green_keep_excl, plane_bias=0.18 if is_ochre_232 else -0.20,
            )
        elif is_r228_mr_fg:
            r228_mr_idx = c_i - n_pre_r228_mr_crest
            is_ochre_228 = (r228_mr_idx in (0, 2, 4))
            r228_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r228_mr_root,
                c_under=c_r228_mr_moss,
                c_mid=c_r228_mr_ochre if is_ochre_228 else c_r228_mr_moss,
                c_sun=c_r228_mr_ochre if is_ochre_228 else c_r228_mr_moss,
                c_edge=c_r228_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_228 else 0.30, edge_strength=0.58 if is_ochre_228 else 0.42,
                face_excl_mask=r228_green_keep_excl, plane_bias=0.18 if is_ochre_228 else -0.20,
            )
        elif is_r224_mr_fg:
            r224_mr_idx = c_i - n_pre_r224_mr_crest
            is_ochre_224 = (r224_mr_idx in (0, 2, 4))
            r224_green_keep_excl = (wildflower_excl_mask | char_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.072)))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r224_mr_root,
                c_under=c_r224_mr_moss,
                c_mid=c_r224_mr_ochre if is_ochre_224 else c_r224_mr_moss,
                c_sun=c_r224_mr_ochre if is_ochre_224 else c_r224_mr_moss,
                c_edge=c_r224_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_224 else 0.30, edge_strength=0.58 if is_ochre_224 else 0.42,
                face_excl_mask=r224_green_keep_excl, plane_bias=0.18 if is_ochre_224 else -0.20,
            )
        elif is_r220_mr_fg:
            r220_mr_idx = c_i - n_pre_r220_mr_crest
            is_ochre_220 = (r220_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r220_mr_root,
                c_under=c_r220_mr_moss,
                c_mid=c_r220_mr_ochre if is_ochre_220 else c_r220_mr_moss,
                c_sun=c_r220_mr_ochre if is_ochre_220 else c_r220_mr_moss,
                c_edge=c_r220_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_220 else 0.30, edge_strength=0.58 if is_ochre_220 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_220 else -0.20,
            )
        elif is_r216_mr_fg:
            r216_mr_idx = c_i - n_pre_r216_mr_crest
            is_ochre_216 = (r216_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r216_mr_root,
                c_under=c_r216_mr_moss,
                c_mid=c_r216_mr_ochre if is_ochre_216 else c_r216_mr_moss,
                c_sun=c_r216_mr_ochre if is_ochre_216 else c_r216_mr_moss,
                c_edge=c_r216_mr_ochre,
                alpha=0.72,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_216 else 0.30, edge_strength=0.58 if is_ochre_216 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_216 else -0.20,
            )
        elif is_r212_mr_fg:
            r212_mr_idx = c_i - n_pre_r212_mr_crest
            is_ochre_212 = (r212_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r212_mr_root,
                c_under=c_r212_mr_moss,
                c_mid=c_r212_mr_ochre if is_ochre_212 else c_r212_mr_moss,
                c_sun=c_r212_mr_ochre if is_ochre_212 else c_r212_mr_moss,
                c_edge=c_r212_mr_ochre,
                alpha=0.74,
                blade_seed=sd_cr,
                sun_boost=0.68 if is_ochre_212 else 0.30, edge_strength=0.58 if is_ochre_212 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_212 else -0.20,
            )
        elif is_r208_mr_fg:
            r208_mr_idx = c_i - n_pre_r208_mr_crest
            is_ochre_208 = (r208_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r208_mr_root,
                c_under=c_r208_mr_moss,
                c_mid=c_r208_mr_ochre if is_ochre_208 else c_r208_mr_moss,
                c_sun=c_r208_mr_ochre if is_ochre_208 else c_r208_mr_moss,
                c_edge=c_r208_mr_ochre,
                alpha=0.76,
                blade_seed=sd_cr,
                sun_boost=0.70 if is_ochre_208 else 0.30, edge_strength=0.60 if is_ochre_208 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_208 else -0.20,
            )
        elif is_r204_mr_fg:
            r204_mr_idx = c_i - n_pre_r204_mr_crest
            is_ochre_204 = (r204_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r204_mr_root,
                c_under=c_r204_mr_moss,
                c_mid=c_r204_mr_ochre if is_ochre_204 else c_r204_mr_moss,
                c_sun=c_r204_mr_ochre if is_ochre_204 else c_r204_mr_moss,
                c_edge=c_r204_mr_ochre,
                alpha=0.78,
                blade_seed=sd_cr,
                sun_boost=0.70 if is_ochre_204 else 0.30, edge_strength=0.60 if is_ochre_204 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_204 else -0.20,
            )
        elif is_r200_mr_fg:
            r200_mr_idx = c_i - n_pre_r200_mr_crest
            is_ochre_200 = (r200_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r200_mr_root,
                c_under=c_r200_mr_moss,
                c_mid=c_r200_mr_ochre if is_ochre_200 else c_r200_mr_moss,
                c_sun=c_r200_mr_ochre if is_ochre_200 else c_r200_mr_moss,
                c_edge=c_r200_mr_ochre,
                alpha=0.80,
                blade_seed=sd_cr,
                sun_boost=0.72 if is_ochre_200 else 0.30, edge_strength=0.62 if is_ochre_200 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_200 else -0.20,
            )
        elif is_r196_fl_reed:
            r196_fl_idx = c_i - n_pre_r196_fl_crest
            is_wheat_196 = (r196_fl_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r196_fl_root,
                c_under=c_r196_fl_moss,
                c_mid=c_r196_fl_wheat if is_wheat_196 else c_r196_fl_moss_mid,
                c_sun=c_r196_fl_wheat if is_wheat_196 else c_r196_fl_moss_mid,
                c_edge=c_r196_fl_wheat,
                alpha=0.76,
                blade_seed=sd_cr,
                sun_boost=0.72 if is_wheat_196 else 0.28, edge_strength=0.62 if is_wheat_196 else 0.40,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_wheat_196 else -0.20,
            )
        elif is_r194_mr_fg:
            r194_mr_idx = c_i - n_pre_r194_mr_crest
            is_ochre_194 = (r194_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r194_mr_root,
                c_under=c_r194_mr_moss,
                c_mid=c_r194_mr_ochre if is_ochre_194 else c_r194_mr_moss,
                c_sun=c_r194_mr_ochre if is_ochre_194 else c_r194_mr_moss,
                c_edge=c_r194_mr_ochre,
                alpha=0.82,
                blade_seed=sd_cr,
                sun_boost=0.72 if is_ochre_194 else 0.30, edge_strength=0.62 if is_ochre_194 else 0.42,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_194 else -0.20,
            )
        elif is_r192_fl_reed:
            r192_fl_idx = c_i - n_pre_r192_fl_crest
            is_ochre_192 = (r192_fl_idx in (1, 3, 5))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r192_fl_root,
                c_under=c_r192_fl_moss,
                c_mid=c_r192_fl_ochre if is_ochre_192 else c_r192_fl_moss_mid,
                c_sun=c_r192_fl_ochre if is_ochre_192 else c_r192_fl_moss_mid,
                c_edge=c_r192_fl_ochre,
                alpha=0.74,
                blade_seed=sd_cr,
                sun_boost=0.70 if is_ochre_192 else 0.28, edge_strength=0.60 if is_ochre_192 else 0.40,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.18 if is_ochre_192 else -0.20,
            )
        elif is_r190_lr_cradle:
            r190_lr_idx = c_i - n_pre_r190_lr_crest
            is_straw_190 = (r190_lr_idx in (1, 3))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r190_lr_root,
                c_under=c_r190_lr_moss,
                c_mid=c_r190_lr_straw if is_straw_190 else c_r190_lr_moss,
                c_sun=c_r190_lr_straw if is_straw_190 else c_r190_lr_moss,
                c_edge=c_r190_lr_straw,
                alpha=0.88,
                blade_seed=sd_cr,
                sun_boost=0.76 if is_straw_190 else 0.34, edge_strength=0.66 if is_straw_190 else 0.44,
                face_excl_mask=face_excl_mask, plane_bias=0.20 if is_straw_190 else -0.22,
            )
        elif is_r190_mr_meadow:
            r190_mr_idx = c_i - n_pre_r190_mr_crest
            is_wheat_190 = (r190_mr_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r190_mr_root,
                c_under=c_r190_mr_ochre,
                c_mid=c_r190_mr_wheat if is_wheat_190 else c_r190_mr_ochre,
                c_sun=c_r190_mr_wheat if is_wheat_190 else c_r190_mr_ochre,
                c_edge=c_r190_mr_wheat,
                alpha=0.86,
                blade_seed=sd_cr,
                sun_boost=0.78 if is_wheat_190 else 0.54, edge_strength=0.68 if is_wheat_190 else 0.54,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.20 if is_wheat_190 else -0.10,
            )
        elif is_r186_fl_reed:
            r186_idx = c_i - n_pre_r186_crest
            is_gold_186 = (r186_idx in (1, 3))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r186_reed_root,
                c_under=c_r186_olive_sage,
                c_mid=c_r186_gold_ochre if is_gold_186 else c_r186_olive_sage,
                c_sun=c_r186_gold_ochre if is_gold_186 else c_r186_olive_sage,
                c_edge=c_r186_gold_ochre,
                alpha=0.84,
                blade_seed=sd_cr,
                sun_boost=0.72 if is_gold_186 else 0.36, edge_strength=0.64 if is_gold_186 else 0.44,
                face_excl_mask=(face_excl_mask | char_mask), plane_bias=0.18 if is_gold_186 else -0.18,
            )
        elif is_r182_fr_plume:
            r182_idx = c_i - n_pre_r182_crest
            is_gold_182 = (r182_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r182_moss_root,
                c_under=c_r182_deep_moss,
                c_mid=c_r182_olive_gold if is_gold_182 else c_r182_warm_ochre,
                c_sun=c_r182_olive_gold if is_gold_182 else c_r182_warm_ochre,
                c_edge=c_r182_olive_gold,
                alpha=0.88,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_gold_182 else 0.56, edge_strength=0.72 if is_gold_182 else 0.58,
                face_excl_mask=(wildflower_excl_mask | char_mask), plane_bias=0.22 if is_gold_182 else -0.10,
            )
        elif is_r180_fl_arch:
            r180_idx = c_i - n_pre_r180_crest
            is_gold_180 = (r180_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r180_moss_root,
                c_under=c_r180_deep_moss,
                c_mid=c_r180_olive_mid if is_gold_180 else c_r180_deep_moss,
                c_sun=c_r180_olive_hi if is_gold_180 else c_r180_olive_mid,
                c_edge=c_r180_olive_hi,
                alpha=0.88,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_gold_180 else 0.42, edge_strength=0.72 if is_gold_180 else 0.52,
                face_excl_mask=(face_excl_mask | char_mask), plane_bias=0.22 if is_gold_180 else -0.16,
            )
        elif is_r176_fl_reed:
            r176_idx = c_i - n_pre_r176_crest
            is_olive_176 = (r176_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r176_moss_root,
                c_under=c_r176_deep_moss,
                c_mid=c_r176_gold_olive if is_olive_176 else c_r176_deep_moss,
                c_sun=c_r176_olive_edge if is_olive_176 else c_r176_gold_olive,
                c_edge=c_r176_olive_edge,
                alpha=0.90,
                blade_seed=sd_cr,
                sun_boost=0.76 if is_olive_176 else 0.34, edge_strength=0.66 if is_olive_176 else 0.46,
                face_excl_mask=face_excl_mask, plane_bias=0.20 if is_olive_176 else -0.20,
            )
        elif is_r174_lr_hair:
            r174_idx = c_i - n_pre_r174_crest
            is_ochre_174 = (r174_idx in (1, 3))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r174_dark_root,
                c_under=c_r174_dark_olive,
                c_mid=c_r174_warm_ochre if is_ochre_174 else c_r174_dark_olive,
                c_sun=c_r174_ochre_rim if is_ochre_174 else c_r174_warm_ochre,
                c_edge=c_r174_ochre_rim,
                alpha=0.90,
                blade_seed=sd_cr,
                sun_boost=0.78 if is_ochre_174 else 0.34, edge_strength=0.68 if is_ochre_174 else 0.44,
                face_excl_mask=face_excl_mask, plane_bias=0.20 if is_ochre_174 else -0.22,
            )
        elif is_r172_lt_arch:
            r172_idx = c_i - n_pre_r172_crest
            is_sun_172 = (r172_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r172_moss_root,
                c_under=c_r172_deep_moss,
                c_mid=c_r172_gold_olive if is_sun_172 else c_r172_deep_moss,
                c_sun=c_r172_sun_olive if is_sun_172 else c_r172_gold_olive,
                c_edge=c_r172_sun_olive,
                alpha=0.90 if is_sun_172 else 0.90,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_sun_172 else 0.36, edge_strength=0.70 if is_sun_172 else 0.48,
                face_excl_mask=face_excl_mask, plane_bias=0.22 if is_sun_172 else -0.22,
            )
        elif is_r168_ll_arch:
            r168_idx = c_i - n_pre_r168_crest
            is_ochre_168 = (r168_idx in (1, 3, 5))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r168_moss_under,
                c_under=c_r168_moss_under,
                c_mid=c_r168_ochre_mid if is_ochre_168 else c_r168_moss_body,
                c_sun=c_r168_ochre_hi if is_ochre_168 else c_r168_ochre_mid,
                c_edge=c_r168_ochre_hi,
                alpha=0.92 if is_ochre_168 else 0.90,
                blade_seed=sd_cr,
                sun_boost=0.82 if is_ochre_168 else 0.66, edge_strength=0.74,
                face_excl_mask=face_excl_mask, plane_bias=0.24 if is_ochre_168 else -0.14,
            )
        elif is_r166_flank_reed:
            r166_idx = c_i - n_pre_r166_crest
            is_gold_166 = (r166_idx in (0, 2, 4))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r166_moss_root,
                c_under=c_r166_moss_root,
                c_mid=c_r166_olive_gold if is_gold_166 else c_r166_moss_body,
                c_sun=c_r166_gold_rim if is_gold_166 else c_r166_olive_gold,
                c_edge=c_r166_gold_rim,
                alpha=0.92 if is_gold_166 else 0.90,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_gold_166 else 0.64, edge_strength=0.72,
                face_excl_mask=face_excl_mask, plane_bias=0.22 if is_gold_166 else -0.14,
            )
        elif is_r164_left_reed:
            r164_idx = c_i - n_pre_r164_crest
            is_gold_reed = (r164_idx in (1, 3))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r164_reed_root,
                c_under=c_r164_reed_root,
                c_mid=c_r164_reed_gold if is_gold_reed else c_r164_reed_olive,
                c_sun=c_r164_reed_tip,
                c_edge=c_r164_reed_tip,
                alpha=0.92 if is_gold_reed else 0.90,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_gold_reed else 0.68, edge_strength=0.72,
                face_excl_mask=face_excl_mask, plane_bias=0.22,
            )
        elif is_r162_hair_straw:
            r162_idx = c_i - n_pre_r162_crest
            if r162_idx < 4:
                # Right-side hair-tuck sunlit golden-olive blades with warm-ochre tips
                is_bright_tuck = (r162_idx in (1, 3))
                _draw_cantilever_ribbon_blade(
                    canvas, pose_cr,
                    c_root=c_r162_tuck_root,
                    c_under=c_r162_tuck_root,
                    c_mid=c_r162_tuck_olive if is_bright_tuck else c_r160_arch_moss,
                    c_sun=c_r162_tuck_tip,
                    c_edge=c_r162_tuck_tip,
                    alpha=0.92 if is_bright_tuck else 0.90,
                    blade_seed=sd_cr,
                    sun_boost=0.82 if is_bright_tuck else 0.68, edge_strength=0.72,
                    face_excl_mask=face_excl_mask, plane_bias=0.22,
                )
            else:
                # Left-third varied-width arching blades with golden-straw sunlit rims
                is_straw_body = (r162_idx in (4, 6))
                _draw_cantilever_ribbon_blade(
                    canvas, pose_cr,
                    c_root=c_r162_tuck_root,
                    c_under=c_r162_tuck_root,
                    c_mid=c_r162_straw_mid if is_straw_body else c_r162_tuck_olive,
                    c_sun=c_r162_straw_rim,
                    c_edge=c_r162_straw_rim,
                    alpha=0.93 if is_straw_body else 0.91,
                    blade_seed=sd_cr,
                    sun_boost=0.84 if is_straw_body else 0.72, edge_strength=0.76,
                    face_excl_mask=face_excl_mask, plane_bias=0.24,
                )
        elif is_r160_left_arch:
            r160_idx = c_i - n_pre_r160_crest
            is_ochre_r160 = (r160_idx in (1, 3))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r160_arch_root,
                c_under=c_r160_arch_root,
                c_mid=c_r160_arch_ochre if is_ochre_r160 else c_r160_arch_moss,
                c_sun=c_r160_arch_edge if is_ochre_r160 else c_r160_arch_ochre,
                c_edge=c_r160_arch_edge,
                alpha=0.92 if is_ochre_r160 else 0.94,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_ochre_r160 else 0.62, edge_strength=0.68,
                face_excl_mask=face_excl_mask, plane_bias=0.24,
            )
        elif is_r158_hem_tuft:
            r158_idx = c_i - n_pre_r158_crest
            is_gold_r158 = (r158_idx % 2 == 1)
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r158_moss_root,
                c_under=c_r158_moss_root,
                c_mid=c_r158_gold_olive if is_gold_r158 else c_r158_moss_mid,
                c_sun=c_r158_gold_edge if is_gold_r158 else c_r158_gold_olive,
                c_edge=c_r158_gold_edge,
                alpha=0.88 if is_gold_r158 else 0.90,
                blade_seed=sd_cr,
                sun_boost=0.78 if is_gold_r158 else 0.56, edge_strength=0.62,
                face_excl_mask=face_excl_mask, plane_bias=0.22,
            )
        elif is_r156_env_tuft:
            r156_idx = c_i - n_pre_r156_crest
            is_ochre_r156 = (r156_idx in (1, 3, 5, 7))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r156_olive_root,
                c_under=c_r156_olive_root,
                c_mid=c_r156_ochre_mid if is_ochre_r156 else c_r156_olive_mid,
                c_sun=c_r156_ochre_edge if is_ochre_r156 else c_r156_ochre_mid,
                c_edge=c_r156_ochre_edge,
                alpha=0.91 if r156_idx in (0, 1, 2, 6, 7) else 0.85,
                blade_seed=sd_cr,
                sun_boost=0.80 if is_ochre_r156 else 0.62, edge_strength=0.68,
                face_excl_mask=face_excl_mask, plane_bias=0.24,
            )
        elif is_r154_fg_clump:
            r154_idx = c_i - n_pre_r154_crest
            is_sage_r154 = (r154_idx in (1, 3, 9))
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r154_dark_olive,
                c_under=c_r154_dark_olive,
                c_mid=c_r154_sage_mid if is_sage_r154 else c_r154_olive_body,
                c_sun=c_r154_sage_edge if is_sage_r154 else c_r154_sage_mid,
                c_edge=c_r154_sage_edge,
                alpha=0.92 if r154_idx < 4 else 0.86,
                blade_seed=sd_cr,
                sun_boost=0.76 if is_sage_r154 else 0.56, edge_strength=0.66,
                face_excl_mask=face_excl_mask, plane_bias=0.24,
            )
        elif is_r152_fg_arch:
            r152_idx = c_i - n_pre_r152_crest
            is_ochre_r152 = (r152_idx % 2 == 0)
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r152_moss_dark,
                c_under=c_r152_moss_dark,
                c_mid=c_r152_ochre_mid if is_ochre_r152 else c_r152_moss_mid,
                c_sun=c_r152_ochre_hi if is_ochre_r152 else c_r152_ochre_mid,
                c_edge=c_r152_ochre_hi,
                alpha=0.90 if r152_idx in (0, 1, 6, 7) else 0.84,
                blade_seed=sd_cr,
                sun_boost=0.82 if is_ochre_r152 else 0.66, edge_strength=0.68,
                face_excl_mask=face_excl_mask, plane_bias=0.22,
            )
        elif is_r150_hem_ribbon:
            r150_idx = c_i - n_pre_r150_crest
            is_ochre_r150 = (r150_idx % 2 == 0)
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r150_rib_under,
                c_under=c_r150_rib_under,
                c_mid=c_r150_rib_ochre if is_ochre_r150 else c_r150_rib_olive,
                c_sun=c_r150_rib_ochre, c_edge=c_r150_rib_edge,
                alpha=0.88, blade_seed=sd_cr,
                sun_boost=0.82 if is_ochre_r150 else 0.72, edge_strength=0.68,
                face_excl_mask=face_excl_mask, plane_bias=0.20,
            )
        elif is_r148_fg_arch:
            r148_idx = c_i - n_pre_r148_crest
            is_ochre_r148 = (r148_idx % 2 == 0)
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r148_deep_under,
                c_under=c_r148_deep_under,
                c_mid=c_r148_warm_ochre if is_ochre_r148 else c_r146_gold_olive,
                c_sun=c_r148_warm_ochre, c_edge=c_r148_gold_edge,
                alpha=0.94 if r148_idx < 4 else 0.84, blade_seed=sd_cr,
                sun_boost=0.84 if is_ochre_r148 else 0.72, edge_strength=0.70,
                face_excl_mask=face_excl_mask, plane_bias=0.20,
            )
        elif is_r146_fg_ribbon:
            is_ochre_r146 = ((c_i - n_pre_r146_crest) % 2 == 1)
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r146_ribbon_root,
                c_under=c_r146_ribbon_root,
                c_mid=c_r146_sun_ochre if is_ochre_r146 else c_r146_gold_olive,
                c_sun=c_r146_sun_ochre, c_edge=c_r146_ochre_edge,
                alpha=0.94 if (c_i - n_pre_r146_crest) < 5 else 0.86, blade_seed=sd_cr,
                sun_boost=0.82 if is_ochre_r146 else 0.70, edge_strength=0.66,
                face_excl_mask=face_excl_mask, plane_bias=0.18,
            )
        elif is_r128_fg_arch:
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r128_deep_moss,
                c_under=c_r128_deep_moss,
                c_mid=c_r128_gold_olive,
                c_sun=c_r128_gold_olive, c_edge=c_r128_edge_olive,
                alpha=0.95, blade_seed=sd_cr,
                sun_boost=0.68, edge_strength=0.58,
                face_excl_mask=face_excl_mask, plane_bias=0.18,
            )
        elif is_r124_fg_layer:
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_r124_fg_stem,
                c_under=c_r124_fg_stem,
                c_mid=(0.55 * c_r124_fg_stem + 0.45 * c_r124_fg_edge).astype(np.float32),
                c_sun=c_r124_fg_edge, c_edge=c_r124_fg_glint,
                alpha=0.94, blade_seed=sd_cr,
                sun_boost=0.88, edge_strength=0.72,
                face_excl_mask=face_excl_mask, plane_bias=0.14,
            )
        elif is_r81_shd_pocket:
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_olive_moss_root,
                c_under=c_olive_moss_root,
                c_mid=c_r81_shadow_mid,
                c_sun=_C_MOSS_MID, c_edge=_C_SAGE_LO,
                alpha=0.95, blade_seed=sd_cr,
                sun_boost=0.38, edge_strength=0.22,
                face_excl_mask=face_excl_mask, plane_bias=-0.20,
            )
        else:
            _draw_cantilever_ribbon_blade(
                canvas, pose_cr,
                c_root=c_olive_moss_root if is_deep_env else _C_MOSS_MID,
                c_under=_C_MOSS_DEEP if is_deep_env else _C_SAGE_LO,
                c_mid=(_C_SUN_LO if is_r81_left_sunlit else (_C_SAGE_LO if is_deep_env else _C_SUN_LO)),
                c_sun=_C_SUN_HI, c_edge=c_straw_bright,
                alpha=0.95 if is_deep_env else 0.93, blade_seed=sd_cr,
                sun_boost=0.94 if is_r81_left_sunlit else (0.84 if is_right_env else (0.88 if is_left_env else 0.92)),
                edge_strength=0.68 if is_r81_left_sunlit else (0.58 if is_right_env else (0.62 if is_left_env else 0.64)),
                face_excl_mask=face_excl_mask, plane_bias=0.32 if is_r81_left_sunlit else 0.30,
            )

    # Round 156: 4 tall foreground seed-head stalks rising on the left third (overlapping horizon & dress hem)
    # and right foreground so Amy feels deeply nestled inside the meadow (face_excl_mask keeps sunlit cheek 100% clear!)
    r156_seed_stalks = [
        # (u_root, y_off, len_px, wid_px, lean_deg, droop_deg, stiff, seed)
        (0.056, 20.0, 560.0, 7.6,  20.0,  38.0, 0.96, 1564.1),  # tall left-third seed-head stalk past horizon
        (0.136, 20.0, 520.0, 7.2,  24.0,  42.0, 0.94, 1564.5),  # tall left-third arching seed-head stalk
        (0.184, 22.0, 446.0, 6.8,  14.0,  28.0, 0.92, 1564.9),  # mid-left seed-head stalk crossing left dress hem
        (0.916, 20.0, 468.0, 7.0, -20.0, -36.0, 0.94, 1565.3),  # right-foreground seed-head stalk behind hair
    ]
    for u_sk, y_sk, len_sk, wid_sk, lean_sk, droop_sk, st_sk, sd_sk in r156_seed_stalks:
        pose_r156_sh = tm.eval_05_03a_cantilever_blade_pose(
            x_root=u_sk * float(W), y_root=float(H) + y_sk * s, depth=0.992, length=len_sk * s,
            base_angle_rad=-0.5 * math.pi + math.radians(lean_sk),
            rest_droop_rad=math.radians(droop_sk * 0.72),
            t_sec=t_wind, n_segments=8, stiffness=st_sk,
            gust_settle=gust_settle, width_base=wid_sk * s, blade_seed=sd_sk,
            x_span=float(W), wind_amp=0.26, flat_brush_fullness=0.86,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_r156_sh,
            c_root=c_r156_olive_root, c_under=c_r156_olive_mid,
            c_mid=c_r156_ochre_mid, c_sun=c_r156_ochre_edge, c_edge=c_straw_bright,
            alpha=0.86, blade_seed=sd_sk, sun_boost=0.72, edge_strength=0.46,
            face_excl_mask=face_excl_mask, plane_bias=0.18,
        )
        _draw_wispy_seed_head(canvas, pose_r156_sh, s, draw_stamp, fp_b, blade_seed=sd_sk)

    # Layer 4a-r138 (Round 138): Fuller left-foreground & mid-left (x ~ 0.00..0.28) arching broad-brush gouache grass fronds
    # (sunlit golden-ochre outer highlights #DAC65E/#E8D878 over deeper olive-moss bases #2C3A16/#3E4D1F) rising naturally
    # past the horizon line while keeping Amy's face & sunlit cheek 100% unobstructed and exact hold stillness == 0.0!
    c_r138_fg_root  = np.array([0.173, 0.227, 0.086], dtype=np.float32)  # #2C3A16 deep olive-moss foreground frond base
    c_r138_fg_under = np.array([0.243, 0.302, 0.122], dtype=np.float32)  # #3E4D1F shaded olive-moss frond underside
    c_r138_fg_mid   = np.array([0.620, 0.643, 0.251], dtype=np.float32)  # #9EA440 broad-brush golden-olive frond body
    c_r138_fg_sun   = np.array([0.855, 0.776, 0.369], dtype=np.float32)  # #DAC65E sunlit golden-ochre outer highlight
    c_r138_fg_edge  = np.array([0.910, 0.847, 0.471], dtype=np.float32)  # #E8D878 luminous golden-straw frond edge
    r138_left_fg_specs = [
        # (u_root, y_off, len_px, wid_px, lean_deg, droop_deg, stiff, seed)
        (0.010, 18.0, 624.0, 19.6,  18.0,  38.0, 1.04, 1380.1),
        (0.052, 18.0, 594.0, 18.4,  23.0,  46.0, 1.02, 1380.5),
        (0.098, 20.0, 562.0, 17.6,  26.0,  50.0, 1.00, 1380.9),
        (0.148, 20.0, 534.0, 16.4,  20.0,  42.0, 0.98, 1381.3),
        (0.204, 20.0, 504.0, 15.6,  18.0,  38.0, 0.96, 1381.7),
        (0.258, 22.0, 474.0, 14.8, -16.0, -34.0, 0.95, 1382.1),
        (0.124, 20.0, 492.0, 15.2, -14.0, -30.0, 0.96, 1382.5),
    ]
    for r138_i, (u_l, y_l, len_l, wid_l, lean_l, droop_l, st_l, sd_l) in enumerate(r138_left_fg_specs):
        pose_r138 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=u_l * float(W), y_root=float(H) + y_l * s, depth=0.985, length=len_l * s,
            base_angle_rad=-0.5 * math.pi + math.radians(lean_l),
            rest_droop_rad=math.radians(droop_l * 0.72),
            t_sec=t_wind, n_segments=9, stiffness=st_l,
            gust_settle=gust_settle, width_base=wid_l * s, blade_seed=sd_l,
            x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.88,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_r138,
            c_root=c_r138_fg_root,
            c_under=c_r138_fg_under,
            c_mid=c_r138_fg_mid,
            c_sun=c_r138_fg_sun,
            c_edge=c_r138_fg_edge,
            alpha=0.94, blade_seed=sd_l,
            sun_boost=0.84, edge_strength=0.64,
            face_excl_mask=face_excl_mask,
            plane_bias=0.24 if (r138_i % 2 == 0) else -0.14,
        )

    # Layer 4a-r140 (Round 140): Bolder, sweeping curved broad-brush gouache foreground framing grass blades
    # (deep olive-umber bases #2B3411/#3A4519 transitioning into warm sunlit straw-gold edges #D6C269/#E6D682)
    # framing Amy's reclining silhouette cleanly without obscuring her sunlit face/neck or white linen dress,
    # strictly locked to cantilever t_wind/gust_settle (exact zero-boiling hold == 0.0)!
    c_r140_fg_root  = np.array([0.169, 0.204, 0.067], dtype=np.float32)  # #2B3411 deep olive-umber framing grass base
    c_r140_fg_under = np.array([0.227, 0.271, 0.098], dtype=np.float32)  # #3A4519 shaded olive-umber blade underside
    c_r140_fg_mid   = np.array([0.525, 0.549, 0.212], dtype=np.float32)  # #868C36 rich broad-brush olive-straw mid-blade
    c_r140_fg_sun   = np.array([0.839, 0.761, 0.412], dtype=np.float32)  # #D6C269 warm sunlit straw-gold blade highlight
    c_r140_fg_edge  = np.array([0.902, 0.839, 0.510], dtype=np.float32)  # #E6D682 luminous straw-gold sweeping edge
    r140_fg_frame_specs = [
        # (u_root, y_off, len_px, wid_px, lean_deg, droop_deg, stiff, seed)
        # Left sweeping curved foreground framing cluster (stays clear of Amy's white dress torso & face)
        (0.006, 16.0, 560.0, 23.5,  14.0,  34.0, 1.04, 1400.1),
        (0.044, 16.0, 520.0, 22.0,  19.0,  42.0, 1.02, 1400.5),
        (0.088, 18.0, 470.0, 21.0,  22.0,  46.0, 1.00, 1400.9),
        (0.140, 20.0, 340.0, 19.5,  16.0,  36.0, 0.98, 1401.3),
        (0.024, 18.0, 410.0, 20.5, -10.0, -24.0, 1.01, 1401.7),
        # Lower-edge subtle deep-umber anchor sweeps strictly below Amy's white linen dress
        (0.215, 22.0, 165.0, 18.5,  26.0,  44.0, 0.96, 1402.1),
        (0.460, 22.0, 148.0, 17.5, -24.0, -40.0, 0.96, 1402.5),
        # Right sweeping curved foreground framing cluster (frames outer dark hair without touching face/neck)
        (0.896, 18.0, 460.0, 21.0, -22.0, -46.0, 1.00, 1402.9),
        (0.946, 16.0, 520.0, 22.5, -18.0, -40.0, 1.02, 1403.3),
        (0.986, 16.0, 560.0, 23.5, -14.0, -34.0, 1.04, 1403.7),
    ]
    dress_and_face_excl = (face_excl_mask | char_mask)
    for r140_i, (u_l, y_l, len_l, wid_l, lean_l, droop_l, st_l, sd_l) in enumerate(r140_fg_frame_specs):
        pose_r140 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=u_l * float(W), y_root=float(H) + y_l * s, depth=0.992, length=len_l * s,
            base_angle_rad=-0.5 * math.pi + math.radians(lean_l),
            rest_droop_rad=math.radians(droop_l * 0.72),
            t_sec=t_wind, n_segments=9, stiffness=st_l,
            gust_settle=gust_settle, width_base=wid_l * s, blade_seed=sd_l,
            x_span=float(W), wind_amp=0.25, flat_brush_fullness=0.92,
        )
        _draw_cantilever_ribbon_blade(
            canvas, pose_r140,
            c_root=c_r140_fg_root,
            c_under=c_r140_fg_under,
            c_mid=c_r140_fg_mid,
            c_sun=c_r140_fg_sun,
            c_edge=c_r140_fg_edge,
            alpha=0.95, blade_seed=sd_l,
            sun_boost=0.76, edge_strength=0.68,
            face_excl_mask=dress_and_face_excl,
            plane_bias=0.22 if (r140_i % 2 == 0) else -0.18,
        )

    # Round 83 + Round 96 + Round 107 + Round 111: Lower-foreground sage-olive shading glaze + deeper very
    # bottom-edge olive-moss foreground grass roots (v in 0.86..1.00) for shallow-DOF framing (strictly outside Amy!)
    fg_depth_m = (
        np.clip((yy_fc / float(H) - 0.54) / 0.20, 0.0, 1.0)
        * (~char_mask).astype(np.float32)
        * (~face_excl_mask).astype(np.float32)
        * 0.105
    )[..., None].astype(np.float32)
    c_fg_r83_moss = np.array([0.264, 0.338, 0.148], dtype=np.float32)[None, None, :]
    canvas[:] = canvas * (1.0 - fg_depth_m) + c_fg_r83_moss * fg_depth_m
    bot_root_r111 = (
        (np.clip((yy_fc / float(H) - 0.85) / 0.15, 0.0, 1.0) ** 1.35)
        * (~char_mask).astype(np.float32)
        * (~face_excl_mask).astype(np.float32)
        * 0.34
    )[..., None].astype(np.float32)
    c_fg_r111_root = np.array([0.172, 0.228, 0.088], dtype=np.float32)[None, None, :]  # #2C3A16 deep olive-moss bottom-edge root
    canvas[:] = canvas * (1.0 - bot_root_r111) + c_fg_r111_root * bot_root_r111

    # Layer 4b (Round 63 + Round 66 + Round 73): Subtle tiny warm-cream meadow wildflowers nestled naturally in the
    #   foreground grass framing Amy's dress & dark hair (locked to cantilever wind phase -> 0.0 hold drift, 0% face!)
    fg_flowers = [
        # (u_x, v_y, radius_px, stem_len_px, lean_rad, droop_rad) — mid-left & mid-right organic meadow blossoms
        (0.095, 0.705, 5.2, 46.0,  0.22,  0.20),
        (0.168, 0.785, 5.8, 50.0,  0.26,  0.22),
        (0.242, 0.642, 4.6, 42.0, -0.18, -0.16),
        (0.312, 0.678, 4.4, 38.0,  0.24,  0.20),
        (0.768, 0.578, 5.4, 44.0, -0.20, -0.18),
        (0.832, 0.556, 4.8, 40.0,  0.18,  0.16),
        (0.882, 0.672, 5.0, 44.0, -0.24, -0.20),
        (0.848, 0.845, 5.6, 46.0,  0.20,  0.18),
        # Round 105: Extra crisp tiny sunlit white wildflowers nestled naturally in mid/foreground grass (clear of face!)
        (0.132, 0.862, 4.4, 42.0,  0.22,  0.18),
        (0.286, 0.742, 4.2, 38.0, -0.18, -0.16),
        (0.398, 0.692, 4.0, 36.0,  0.20,  0.18),
        (0.922, 0.768, 4.6, 42.0, -0.22, -0.18),
        (0.926, 0.768, 5.4, 48.0, -0.18, -0.18),
        # Round 66: Delicate tiny white wildflowers nestled over Amy's lower white dress hem & outer dark hair edge
        (0.278, 0.856, 4.6, 38.0,  0.20,  0.18),
        (0.386, 0.884, 4.4, 34.0, -0.18, -0.16),
        (0.478, 0.872, 4.2, 34.0,  0.16,  0.14),
        (0.862, 0.812, 4.6, 40.0, -0.22, -0.18),
        (0.912, 0.868, 4.8, 38.0, -0.16, -0.16),
        # Round 73: Subtle tiny warm-cream meadow wildflowers framing Amy's dress & dark hair (face 100% clear!)
        (0.132, 0.846, 4.6, 40.0,  0.22,  0.18),
        (0.214, 0.742, 4.2, 36.0, -0.16, -0.14),
        (0.344, 0.728, 4.0, 34.0,  0.18,  0.16),
        (0.432, 0.902, 4.4, 34.0, -0.18, -0.16),
        (0.794, 0.654, 4.6, 40.0, -0.20, -0.18),
        (0.812, 0.888, 4.8, 42.0, -0.18, -0.16),
        (0.954, 0.822, 4.6, 42.0, -0.22, -0.18),
        # Round 79: 8 tiny soft warm-ivory wildflower dabs tucked organically into sunlit mid/foreground grass
        # (locked to cantilever grass sway, strictly clear of Amy's face, white dress & indigo hair silhouette!)
        (0.072, 0.565, 4.6, 44.0,  0.18,  0.16),
        (0.156, 0.592, 4.8, 46.0,  0.22,  0.20),
        (0.268, 0.548, 4.4, 40.0, -0.16, -0.14),
        (0.376, 0.562, 4.5, 42.0,  0.20,  0.18),
        (0.494, 0.534, 4.2, 38.0,  0.16,  0.14),
        (0.624, 0.518, 4.3, 38.0, -0.18, -0.16),
        (0.742, 0.506, 4.6, 42.0, -0.20, -0.18),
        (0.896, 0.536, 4.8, 44.0, -0.22, -0.18),
        # Round 150: Replaced fine stippled white dot noise (< 4.2px scatter) with deliberate, larger
        # hand-painted 5-petal gouache daisy clusters (6.4..7.8px, locked to cantilever t_wind -> 0.0 hold drift!)
        (0.862, 0.622, 6.8, 44.0, -0.18, -0.16),
        (0.896, 0.718, 7.4, 46.0, -0.20, -0.18),
        (0.938, 0.668, 6.6, 44.0, -0.22, -0.18),
        (0.954, 0.794, 7.2, 46.0, -0.18, -0.16),
        (0.910, 0.842, 7.6, 44.0, -0.16, -0.16),
        (0.874, 0.892, 6.8, 40.0,  0.18,  0.16),
        (0.942, 0.920, 7.0, 38.0, -0.20, -0.18),
        (0.818, 0.596, 6.4, 42.0,  0.16,  0.14),
        (0.072, 0.828, 7.0, 44.0,  0.22,  0.18),
        (0.122, 0.896, 7.4, 42.0,  0.24,  0.20),
        (0.188, 0.844, 6.6, 40.0, -0.18, -0.16),
        (0.248, 0.906, 6.8, 38.0,  0.20,  0.18),
        (0.326, 0.854, 6.4, 38.0, -0.16, -0.14),
        (0.092, 0.668, 6.4, 44.0,  0.20,  0.18),
        (0.842, 0.668, 6.2, 40.0, -0.18, -0.16),
        (0.904, 0.758, 6.6, 42.0, -0.20, -0.18),
        (0.948, 0.858, 6.4, 40.0, -0.18, -0.16),
        (0.864, 0.928, 6.2, 36.0,  0.16,  0.14),
        (0.148, 0.916, 6.4, 38.0,  0.20,  0.18),
        (0.218, 0.896, 6.0, 36.0, -0.18, -0.16),
        (0.778, 0.612, 6.4, 40.0, -0.18, -0.16),
        (0.838, 0.642, 6.2, 38.0,  0.16,  0.14),
        (0.902, 0.708, 6.8, 42.0, -0.20, -0.18),
        (0.934, 0.792, 6.4, 40.0, -0.18, -0.16),
        (0.886, 0.874, 6.2, 36.0,  0.16,  0.14),
    ]
    # Round 114: Softly feathered 3-4px cream-ivory gouache wildflower dabs (#FBF7EC with subtle warm-ochre center)
    # strictly masked outside BOTH Amy's face AND dilated dark-indigo hair masks (zero stray hair specks, zero 2px squares!)
    fl_cream_bright = np.array([0.962, 0.950, 0.906], dtype=np.float32)  # #FBF7EC-derived Round 114 cream-ivory gouache dab
    fl_ochre_center = np.array([0.851, 0.686, 0.290], dtype=np.float32)  # #D9AF4A subtle warm-ochre wildflower center
    fl_shadow_cup = np.array([0.298, 0.356, 0.168], dtype=np.float32)    # crisp dark-olive calyx shadow for pop
    for ffi, (fu_x, fu_y, fr_px, fstem_l, flean_r, fdroop_r) in enumerate(fg_flowers):
        ffx = fu_x * float(W)
        ffy = fu_y * float(H)
        stalk_fg = float(fstem_l) * s
        pose_ff = tm.eval_05_03a_cantilever_blade_pose(
            x_root=ffx, y_root=ffy + stalk_fg, depth=0.90, length=stalk_fg,
            base_angle_rad=-0.5 * math.pi + float(flean_r), rest_droop_rad=float(fdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.90,
            gust_settle=gust_settle, width_base=2.5 * s, blade_seed=float(ffi) * 2.7 + 1.3,
            x_span=float(W), wind_amp=0.25,
        )
        tfx = float(pose_ff["points"][-1, 0])
        tfy = float(pose_ff["points"][-1, 1])
        itx = int(np.clip(round(tfx), 0, W - 1))
        ity = int(np.clip(round(tfy), 0, H - 1))
        if wildflower_excl_mask[ity, itx]:
            continue
        # Anchor each wildflower visibly to its own slender cantilever grass stem!
        _draw_cantilever_ribbon_blade(
            canvas, pose_ff,
            c_root=_C_MOSS_DEEP, c_under=_C_MOSS_MID, c_mid=_C_SAGE_LO,
            c_sun=_C_SAGE_HI, c_edge=_C_SUN_LO,
            alpha=0.90, blade_seed=float(ffi) * 2.7 + 1.3,
            sun_boost=0.55, edge_strength=0.22,
            face_excl_mask=wildflower_excl_mask,
        )
        _draw_feathered_gouache_wildflower(
            canvas, tfx, tfy, max(fr_px * 0.78 * s, 3.2 * s), 0.83 * ffi, float(ffi) * 1.37 + 0.5,
            fl_cream_bright, fl_ochre_center, excl_m=wildflower_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup,
        )

    # Round 128: 7 crisp tiny 4-petal white meadow blossoms (#FAF8EE) dotted in the mid-right grass
    # (strictly masked outside face_excl_mask & wildflower_excl_mask, locked to cantilever t_wind -> 0.0 hold drift!)
    r128_4petal_blossoms = [
        (0.642, 0.486, 4.4, 34.0, -0.16, -0.14),
        (0.716, 0.464, 4.6, 36.0,  0.18,  0.16),
        (0.784, 0.518, 4.8, 38.0, -0.18, -0.16),
        (0.848, 0.478, 4.6, 38.0,  0.16,  0.14),
        (0.898, 0.562, 5.0, 40.0, -0.20, -0.18),
        (0.824, 0.614, 4.6, 36.0,  0.18,  0.16),
        (0.928, 0.654, 4.8, 38.0, -0.18, -0.16),
    ]
    c_r128_blossom_white = np.array([0.980, 0.973, 0.933], dtype=np.float32)  # #FAF8EE crisp tiny 4-petal white meadow blossom
    for b4i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r128_4petal_blossoms):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b4 = float(bstem_l) * s
        pose_b4 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b4, depth=0.91, length=stalk_b4,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.91,
            gust_settle=gust_settle, width_base=2.2 * s, blade_seed=float(b4i) * 3.1 + 128.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b4["points"][-1, 0])
        tby = float(pose_b4["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx]:
            continue
        _draw_cantilever_ribbon_blade(
            canvas, pose_b4,
            c_root=_C_MOSS_DEEP, c_under=_C_MOSS_MID, c_mid=_C_SAGE_LO,
            c_sun=_C_SAGE_HI, c_edge=_C_SUN_LO,
            alpha=0.90, blade_seed=float(b4i) * 3.1 + 128.4,
            sun_boost=0.52, edge_strength=0.22,
            face_excl_mask=wildflower_excl_mask,
        )
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.84 * s, 3.3 * s), 0.72 * b4i + 0.35, float(b4i) * 1.9 + 128.0,
            c_r128_blossom_white, fl_ochre_center, excl_m=wildflower_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 140: Delicate crisp 4-petal white wildflowers nestled in the mid/foreground grass around Amy's dress
    # (strictly masked outside face_excl_mask & wildflower_excl_mask, locked to cantilever t_wind -> 0.0 hold drift!)
    r140_4petal_blossoms = [
        (0.112, 0.742, 4.6, 36.0,  0.20,  0.18),
        (0.194, 0.678, 4.4, 34.0, -0.16, -0.14),
        (0.272, 0.696, 4.4, 34.0,  0.18,  0.16),
        (0.358, 0.668, 4.2, 32.0, -0.16, -0.14),
        (0.452, 0.654, 4.2, 32.0,  0.16,  0.14),
        (0.236, 0.904, 4.6, 30.0,  0.18,  0.16),
        (0.342, 0.918, 4.4, 28.0, -0.16, -0.14),
        (0.438, 0.910, 4.4, 28.0,  0.16,  0.14),
        (0.846, 0.748, 4.6, 36.0, -0.18, -0.16),
        (0.908, 0.846, 4.8, 34.0, -0.20, -0.18),
    ]
    c_r140_blossom_white = np.array([0.984, 0.976, 0.941], dtype=np.float32)  # #FBF9F0 delicate crisp 4-petal white wildflower
    for b140i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r140_4petal_blossoms):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b140 = float(bstem_l) * s
        pose_b140 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b140, depth=0.92, length=stalk_b140,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=2.2 * s, blade_seed=float(b140i) * 3.3 + 140.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b140["points"][-1, 0])
        tby = float(pose_b140["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_cantilever_ribbon_blade(
            canvas, pose_b140,
            c_root=c_r140_fg_root, c_under=c_r140_fg_under, c_mid=_C_SAGE_LO,
            c_sun=_C_SAGE_HI, c_edge=c_r140_fg_sun,
            alpha=0.90, blade_seed=float(b140i) * 3.3 + 140.4,
            sun_boost=0.52, edge_strength=0.22,
            face_excl_mask=dress_and_face_excl,
        )
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.86 * s, 3.4 * s), 0.78 * b140i + 0.25, float(b140i) * 2.1 + 140.0,
            c_r140_blossom_white, fl_ochre_center, excl_m=dress_and_face_excl,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 142: Sparse tiny crisp white wildflower dabs (#F9F6EA) nestled in mid/foreground grass
    # (strictly outside dress_and_face_excl & wildflower_excl_mask, locked to cantilever t_wind -> 0.0 hold drift!)
    r142_wildflower_dabs = [
        (0.148, 0.712, 3.8, 30.0,  0.16,  0.14),
        (0.244, 0.652, 3.6, 28.0, -0.14, -0.12),
        (0.412, 0.638, 3.6, 28.0,  0.14,  0.12),
        (0.288, 0.916, 3.8, 26.0, -0.16, -0.14),
        (0.874, 0.786, 3.8, 32.0, -0.18, -0.15),
        (0.926, 0.896, 4.0, 30.0, -0.18, -0.16),
    ]
    c_r142_wildflower_white = np.array([0.976, 0.965, 0.918], dtype=np.float32)  # #F9F6EA sparse tiny crisp white wildflower dab
    for b142i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r142_wildflower_dabs):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b142 = float(bstem_l) * s
        pose_b142 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b142, depth=0.90, length=stalk_b142,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=2.0 * s, blade_seed=float(b142i) * 3.1 + 142.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b142["points"][-1, 0])
        tby = float(pose_b142["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.84 * s, 3.1 * s), 0.64 * b142i + 0.18, float(b142i) * 2.3 + 142.0,
            c_r142_wildflower_white, fl_ochre_center, excl_m=dress_and_face_excl,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 174: 4 tiny sparse warm-ivory (#FAF6E8) wildflower flecks peeking through the upper-right
    # meadow slope behind Amy's dark hair (x in [0.72, 0.96], y in [0.38, 0.60], strictly masked outside
    # wildflower_excl_mask, dress_and_face_excl, and char_mask; locked to cantilever t_wind -> 0.0 hold drift!)
    r174_ur_wildflowers = [
        (0.742, 0.428, 3.4, 24.0, -0.14, -0.12),
        (0.818, 0.472, 3.6, 26.0, -0.16, -0.14),
        (0.892, 0.416, 3.5, 24.0, -0.18, -0.15),
        (0.944, 0.548, 3.6, 28.0, -0.18, -0.16),
    ]
    c_r174_warm_ivory = np.array([0.980, 0.965, 0.910], dtype=np.float32)  # #FAF6E8 sparse upper-right warm-ivory wildflower fleck
    for b174i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r174_ur_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b174 = float(bstem_l) * s
        pose_b174 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b174, depth=0.88, length=stalk_b174,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.9 * s, blade_seed=float(b174i) * 3.1 + 174.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b174["points"][-1, 0])
        tby = float(pose_b174["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.82 * s, 3.1 * s), 0.72 * b174i + 0.22, float(b174i) * 2.5 + 174.0,
            c_r174_warm_ivory, fl_ochre_center, excl_m=(dress_and_face_excl | wildflower_excl_mask),
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 182: 4 tiny crisp white wildflower specks (#FBF8EE) nestled along the far-right foreground
    # & upper-right meadow bank (x in [0.72, 0.96], y in [0.36, 0.78], strictly outside wildflower_excl_mask,
    # dress_and_face_excl, and char_mask; locked to cantilever t_wind -> exact 0.0 hold stillness!)
    r182_fr_wildflowers = [
        (0.758, 0.388, 3.3, 22.0, -0.14, -0.12),
        (0.844, 0.452, 3.5, 24.0, -0.16, -0.14),
        (0.916, 0.568, 3.5, 25.0, -0.18, -0.15),
        (0.952, 0.712, 3.4, 24.0, -0.18, -0.16),
    ]
    c_r182_crisp_white = np.array([0.984, 0.973, 0.933], dtype=np.float32)  # #FBF8EE tiny crisp white wildflower speck
    for b182i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r182_fr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b182 = float(bstem_l) * s
        pose_b182 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b182, depth=0.90, length=stalk_b182,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b182i) * 3.3 + 182.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b182["points"][-1, 0])
        tby = float(pose_b182["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.68 * b182i + 0.18, float(b182i) * 2.7 + 182.0,
            c_r182_crisp_white, fl_ochre_center, excl_m=(dress_and_face_excl | wildflower_excl_mask | char_mask),
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 190: 4 sparse tiny crisp white wildflower specks (#FBF8EE) in the mid-right sunlit meadow
    # behind Amy's hair & shoulder (x in [0.56, 0.96], y in [0.34, 0.72], strictly masked outside
    # wildflower_excl_mask, dress_and_face_excl, and char_mask; locked to cantilever t_wind -> exact 0.0 hold!)
    r190_mr_wildflowers = [
        (0.608, 0.372, 3.2, 22.0, -0.10, -0.10),
        (0.732, 0.446, 3.4, 24.0, -0.14, -0.12),
        (0.848, 0.518, 3.4, 24.0, -0.16, -0.14),
        (0.936, 0.654, 3.3, 24.0, -0.18, -0.15),
    ]
    c_r190_crisp_white = np.array([0.984, 0.973, 0.933], dtype=np.float32)  # #FBF8EE sparse tiny crisp white wildflower speck
    for b190i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r190_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b190 = float(bstem_l) * s
        pose_b190 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b190, depth=0.90, length=stalk_b190,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b190i) * 3.3 + 190.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b190["points"][-1, 0])
        tby = float(pose_b190["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b190i + 0.20, float(b190i) * 2.7 + 190.0,
            c_r190_crisp_white, fl_ochre_center, excl_m=(dress_and_face_excl | wildflower_excl_mask | char_mask),
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 194: 5 tiny crisp warm-ivory (#FAF6EA) wildflower dabs framing Amy's lower dress and right
    # hair edge (x in [0.54, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r194_mr_wildflowers = [
        (0.574, 0.862, 3.2, 22.0, -0.10, -0.10),
        (0.664, 0.824, 3.3, 23.0, -0.12, -0.11),
        (0.748, 0.752, 3.4, 24.0, -0.14, -0.12),
        (0.838, 0.668, 3.4, 24.0, -0.16, -0.14),
        (0.914, 0.594, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r194_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower dab
    for b194i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r194_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b194 = float(bstem_l) * s
        pose_b194 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b194, depth=0.90, length=stalk_b194,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b194i) * 3.3 + 194.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b194["points"][-1, 0])
        tby = float(pose_b194["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if wildflower_excl_mask[iby, ibx] or char_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b194i + 0.20, float(b194i) * 2.7 + 194.0,
            c_r194_warm_ivory, fl_ochre_center, excl_m=(dress_and_face_excl | wildflower_excl_mask | char_mask),
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 198: 5 broader warm olive-ochre (#C4B64E) and sunlit sage (#8A983E) horizontal-diagonal
    # flat-brush meadow dabs + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid
    # foreground meadow (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck,
    # dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
    # wind-locked on-2s via t_wind -> exact 0.0 hold stillness and clean_linen >= 0.46!)
    c_r198_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r198_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r198_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r198_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r198_flt_b = brushes["flat"]
    r198_flt_v = brushes.get("flat_val")
    r198_dab_canvas = canvas.copy()
    r198_lm_dabs = (
        (0.065, 0.640, 0.195, 0.595, 5.0, 14.5, 0),
        (0.115, 0.755, 0.255, 0.708, 5.5, 15.5, 1),
        (0.185, 0.855, 0.325, 0.812, 5.2, 15.0, 0),
        (0.255, 0.675, 0.390, 0.632, 4.8, 14.0, 1),
        (0.315, 0.885, 0.455, 0.842, 5.0, 14.8, 0),
    )
    for d198_i, (u0_198, v0_198, u1_198, v1_198, sag_198, hw_198, kind_198) in enumerate(r198_lm_dabs):
        wdx_198 = (4.2 * math.sin(t_wind * 2.4 + float(d198_i) * 1.1) - 10.0 * gust_settle) * s
        wdy_198 = (1.6 * math.cos(t_wind * 2.1 + float(d198_i) * 0.9) - 2.4 * gust_settle) * s
        c0_198 = c_r198_lm_ochre if kind_198 == 0 else c_r198_lm_sage
        c1_198 = c_r198_lm_sage if kind_198 == 0 else c_r198_lm_ochre
        bi_198 = d198_i % len(r198_flt_b)
        draw_curved_stroke(
            r198_dab_canvas,
            u0_198 * float(W) + wdx_198, v0_198 * float(H) + wdy_198,
            u1_198 * float(W) + wdx_198, v1_198 * float(H) + wdy_198,
            sag_198 * s, hw_198 * s, r198_flt_b[bi_198], c0_198, c1_198, 0.22,
            val_mod_tex=(r198_flt_v[bi_198] if r198_flt_v is not None else None), val_strength=0.055,
        )
    r198_allow_m = (~r198_excl_mask)[..., None]
    canvas[:] = np.where(r198_allow_m, r198_dab_canvas, canvas)
    r198_lm_wildflowers = [
        (0.088, 0.618, 3.2, 22.0, -0.10, -0.10),
        (0.168, 0.728, 3.3, 23.0, -0.11, -0.11),
        (0.246, 0.838, 3.4, 24.0, -0.12, -0.12),
        (0.324, 0.654, 3.3, 23.0, -0.11, -0.11),
        (0.412, 0.872, 3.2, 22.0, -0.10, -0.10),
    ]
    for b198i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r198_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b198 = float(bstem_l) * s
        pose_b198 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b198, depth=0.90, length=stalk_b198,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b198i) * 3.3 + 198.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b198["points"][-1, 0])
        tby = float(pose_b198["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r198_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b198i + 0.22, float(b198i) * 2.7 + 198.0,
            c_r198_wf_ivory, fl_ochre_center, excl_m=r198_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 200: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r200_mr_wildflowers = [
        (0.588, 0.854, 3.2, 22.0, -0.10, -0.10),
        (0.678, 0.814, 3.3, 23.0, -0.12, -0.11),
        (0.762, 0.742, 3.4, 24.0, -0.14, -0.12),
        (0.850, 0.656, 3.4, 24.0, -0.16, -0.14),
        (0.922, 0.586, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r200_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r200_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b200i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r200_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b200 = float(bstem_l) * s
        pose_b200 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b200, depth=0.90, length=stalk_b200,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b200i) * 3.3 + 200.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b200["points"][-1, 0])
        tby = float(pose_b200["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r200_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b200i + 0.24, float(b200i) * 2.7 + 200.0,
            c_r200_warm_ivory, fl_ochre_center, excl_m=r200_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 202: 5 broader warm olive-ochre (#C4B64E) and sunlit sage (#8A983E) horizontal-diagonal
    # flat-brush meadow dabs + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid
    # foreground meadow (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck,
    # dress, and dilated hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask,
    # wind-locked on-2s via t_wind -> exact 0.0 hold stillness and clean_linen >= 0.46!)
    c_r202_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r202_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r202_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r202_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r202_flt_b = brushes["flat"]
    r202_flt_v = brushes.get("flat_val")
    r202_dab_canvas = canvas.copy()
    r202_lm_dabs = (
        (0.062, 0.625, 0.192, 0.580, 5.1, 14.6, 0),
        (0.112, 0.740, 0.252, 0.694, 5.4, 15.4, 1),
        (0.182, 0.842, 0.322, 0.798, 5.2, 15.0, 0),
        (0.250, 0.662, 0.386, 0.620, 4.9, 14.2, 1),
        (0.312, 0.874, 0.452, 0.830, 5.0, 14.8, 0),
    )
    for d202_i, (u0_202, v0_202, u1_202, v1_202, sag_202, hw_202, kind_202) in enumerate(r202_lm_dabs):
        wdx_202 = (4.2 * math.sin(t_wind * 2.4 + float(d202_i) * 1.1 + 0.3) - 10.0 * gust_settle) * s
        wdy_202 = (1.6 * math.cos(t_wind * 2.1 + float(d202_i) * 0.9 + 0.3) - 2.4 * gust_settle) * s
        c0_202 = c_r202_lm_ochre if kind_202 == 0 else c_r202_lm_sage
        c1_202 = c_r202_lm_sage if kind_202 == 0 else c_r202_lm_ochre
        bi_202 = (d202_i + 1) % len(r202_flt_b)
        draw_curved_stroke(
            r202_dab_canvas,
            u0_202 * float(W) + wdx_202, v0_202 * float(H) + wdy_202,
            u1_202 * float(W) + wdx_202, v1_202 * float(H) + wdy_202,
            sag_202 * s, hw_202 * s, r202_flt_b[bi_202], c0_202, c1_202, 0.21,
            val_mod_tex=(r202_flt_v[bi_202] if r202_flt_v is not None else None), val_strength=0.055,
        )
    r202_allow_m = ((~r202_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.074)))[..., None]
    canvas[:] = np.where(r202_allow_m, r202_dab_canvas, canvas)
    r202_lm_wildflowers = [
        (0.084, 0.604, 3.2, 22.0, -0.10, -0.10),
        (0.162, 0.714, 3.3, 23.0, -0.11, -0.11),
        (0.242, 0.824, 3.4, 24.0, -0.12, -0.12),
        (0.320, 0.642, 3.3, 23.0, -0.11, -0.11),
        (0.406, 0.860, 3.2, 22.0, -0.10, -0.10),
    ]
    for b202i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r202_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b202 = float(bstem_l) * s
        pose_b202 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b202, depth=0.90, length=stalk_b202,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b202i) * 3.3 + 202.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b202["points"][-1, 0])
        tby = float(pose_b202["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r202_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b202i + 0.26, float(b202i) * 2.7 + 202.0,
            c_r202_wf_ivory, fl_ochre_center, excl_m=r202_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 204: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r204_mr_wildflowers = [
        (0.580, 0.862, 3.2, 22.0, -0.10, -0.10),
        (0.670, 0.820, 3.3, 23.0, -0.12, -0.11),
        (0.754, 0.748, 3.4, 24.0, -0.14, -0.12),
        (0.842, 0.662, 3.4, 24.0, -0.16, -0.14),
        (0.916, 0.592, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r204_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r204_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b204i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r204_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b204 = float(bstem_l) * s
        pose_b204 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b204, depth=0.90, length=stalk_b204,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b204i) * 3.3 + 204.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b204["points"][-1, 0])
        tby = float(pose_b204["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r204_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b204i + 0.28, float(b204i) * 2.7 + 204.0,
            c_r204_warm_ivory, fl_ochre_center, excl_m=r204_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 206: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory
    # (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r206_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r206_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r206_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r206_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r206_flt_b = brushes["flat"]
    r206_flt_v = brushes.get("flat_val")
    r206_dab_canvas = canvas.copy()
    r206_lm_dabs = (
        (0.066, 0.618, 0.196, 0.574, 5.1, 14.6, 0),
        (0.116, 0.734, 0.256, 0.688, 5.4, 15.4, 1),
        (0.186, 0.836, 0.326, 0.792, 5.2, 15.0, 0),
        (0.254, 0.656, 0.390, 0.614, 4.9, 14.2, 1),
        (0.316, 0.868, 0.456, 0.824, 5.0, 14.8, 0),
    )
    for d206_i, (u0_206, v0_206, u1_206, v1_206, sag_206, hw_206, kind_206) in enumerate(r206_lm_dabs):
        wdx_206 = (4.2 * math.sin(t_wind * 2.4 + float(d206_i) * 1.1 + 0.5) - 10.0 * gust_settle) * s
        wdy_206 = (1.6 * math.cos(t_wind * 2.1 + float(d206_i) * 0.9 + 0.5) - 2.4 * gust_settle) * s
        c0_206 = c_r206_lm_ochre if kind_206 == 0 else c_r206_lm_sage
        c1_206 = c_r206_lm_sage if kind_206 == 0 else c_r206_lm_ochre
        bi_206 = (d206_i + 2) % len(r206_flt_b)
        draw_curved_stroke(
            r206_dab_canvas,
            u0_206 * float(W) + wdx_206, v0_206 * float(H) + wdy_206,
            u1_206 * float(W) + wdx_206, v1_206 * float(H) + wdy_206,
            sag_206 * s, hw_206 * s, r206_flt_b[bi_206], c0_206, c1_206, 0.21,
            val_mod_tex=(r206_flt_v[bi_206] if r206_flt_v is not None else None), val_strength=0.055,
        )
    r206_allow_m = ((~r206_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.074)))[..., None]
    canvas[:] = np.where(r206_allow_m, r206_dab_canvas, canvas)
    r206_lm_wildflowers = [
        (0.088, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.166, 0.708, 3.3, 23.0, -0.11, -0.11),
        (0.246, 0.818, 3.4, 24.0, -0.12, -0.12),
        (0.324, 0.636, 3.3, 23.0, -0.11, -0.11),
        (0.410, 0.854, 3.2, 22.0, -0.10, -0.10),
    ]
    for b206i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r206_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b206 = float(bstem_l) * s
        pose_b206 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b206, depth=0.90, length=stalk_b206,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b206i) * 3.3 + 206.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b206["points"][-1, 0])
        tby = float(pose_b206["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r206_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b206i + 0.30, float(b206i) * 2.7 + 206.0,
            c_r206_wf_ivory, fl_ochre_center, excl_m=r206_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 208: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r208_mr_wildflowers = [
        (0.576, 0.860, 3.2, 22.0, -0.10, -0.10),
        (0.666, 0.816, 3.3, 23.0, -0.12, -0.11),
        (0.750, 0.744, 3.4, 24.0, -0.14, -0.12),
        (0.838, 0.658, 3.4, 24.0, -0.16, -0.14),
        (0.912, 0.588, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r208_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r208_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b208i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r208_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b208 = float(bstem_l) * s
        pose_b208 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b208, depth=0.90, length=stalk_b208,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b208i) * 3.3 + 208.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b208["points"][-1, 0])
        tby = float(pose_b208["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r208_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b208i + 0.32, float(b208i) * 2.7 + 208.0,
            c_r208_warm_ivory, fl_ochre_center, excl_m=r208_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 210: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory
    # (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r210_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r210_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r210_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r210_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r210_flt_b = brushes["flat"]
    r210_flt_v = brushes.get("flat_val")
    r210_dab_canvas = canvas.copy()
    r210_lm_dabs = (
        (0.068, 0.624, 0.198, 0.580, 5.1, 14.6, 0),
        (0.118, 0.740, 0.258, 0.694, 5.4, 15.4, 1),
        (0.188, 0.840, 0.328, 0.796, 5.2, 15.0, 0),
        (0.256, 0.662, 0.392, 0.620, 4.9, 14.2, 1),
        (0.318, 0.872, 0.458, 0.828, 5.0, 14.8, 0),
    )
    for d210_i, (u0_210, v0_210, u1_210, v1_210, sag_210, hw_210, kind_210) in enumerate(r210_lm_dabs):
        wdx_210 = (4.2 * math.sin(t_wind * 2.4 + float(d210_i) * 1.1 + 0.6) - 10.0 * gust_settle) * s
        wdy_210 = (1.6 * math.cos(t_wind * 2.1 + float(d210_i) * 0.9 + 0.6) - 2.4 * gust_settle) * s
        c0_210 = c_r210_lm_ochre if kind_210 == 0 else c_r210_lm_sage
        c1_210 = c_r210_lm_sage if kind_210 == 0 else c_r210_lm_ochre
        bi_210 = (d210_i + 3) % len(r210_flt_b)
        draw_curved_stroke(
            r210_dab_canvas,
            u0_210 * float(W) + wdx_210, v0_210 * float(H) + wdy_210,
            u1_210 * float(W) + wdx_210, v1_210 * float(H) + wdy_210,
            sag_210 * s, hw_210 * s, r210_flt_b[bi_210], c0_210, c1_210, 0.20,
            val_mod_tex=(r210_flt_v[bi_210] if r210_flt_v is not None else None), val_strength=0.055,
        )
    r210_allow_m = ((~r210_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.074)))[..., None]
    canvas[:] = np.where(r210_allow_m, r210_dab_canvas, canvas)
    r210_lm_wildflowers = [
        (0.092, 0.604, 3.2, 22.0, -0.10, -0.10),
        (0.170, 0.714, 3.3, 23.0, -0.11, -0.11),
        (0.250, 0.822, 3.4, 24.0, -0.12, -0.12),
        (0.328, 0.642, 3.3, 23.0, -0.11, -0.11),
        (0.414, 0.858, 3.2, 22.0, -0.10, -0.10),
    ]
    for b210i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r210_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b210 = float(bstem_l) * s
        pose_b210 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b210, depth=0.90, length=stalk_b210,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b210i) * 3.3 + 210.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b210["points"][-1, 0])
        tby = float(pose_b210["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r210_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b210i + 0.34, float(b210i) * 2.7 + 210.0,
            c_r210_wf_ivory, fl_ochre_center, excl_m=r210_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 212: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r212_mr_wildflowers = [
        (0.572, 0.864, 3.2, 22.0, -0.10, -0.10),
        (0.662, 0.818, 3.3, 23.0, -0.12, -0.11),
        (0.746, 0.746, 3.4, 24.0, -0.14, -0.12),
        (0.834, 0.660, 3.4, 24.0, -0.16, -0.14),
        (0.908, 0.590, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r212_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r212_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b212i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r212_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b212 = float(bstem_l) * s
        pose_b212 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b212, depth=0.90, length=stalk_b212,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b212i) * 3.3 + 212.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b212["points"][-1, 0])
        tby = float(pose_b212["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r212_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b212i + 0.36, float(b212i) * 2.7 + 212.0,
            c_r212_warm_ivory, fl_ochre_center, excl_m=r212_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 214: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory
    # (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r214_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r214_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r214_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r214_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r214_flt_b = brushes["flat"]
    r214_flt_v = brushes.get("flat_val")
    r214_dab_canvas = canvas.copy()
    r214_lm_dabs = (
        (0.072, 0.618, 0.202, 0.576, 5.0, 14.6, 0),
        (0.122, 0.734, 0.262, 0.688, 5.3, 15.2, 1),
        (0.192, 0.834, 0.332, 0.790, 5.1, 14.8, 0),
        (0.260, 0.656, 0.396, 0.614, 4.9, 14.2, 1),
        (0.322, 0.866, 0.456, 0.822, 5.0, 14.6, 0),
    )
    for d214_i, (u0_214, v0_214, u1_214, v1_214, sag_214, hw_214, kind_214) in enumerate(r214_lm_dabs):
        wdx_214 = (4.2 * math.sin(t_wind * 2.4 + float(d214_i) * 1.1 + 0.8) - 10.0 * gust_settle) * s
        wdy_214 = (1.6 * math.cos(t_wind * 2.1 + float(d214_i) * 0.9 + 0.8) - 2.4 * gust_settle) * s
        c0_214 = c_r214_lm_ochre if kind_214 == 0 else c_r214_lm_sage
        c1_214 = c_r214_lm_sage if kind_214 == 0 else c_r214_lm_ochre
        bi_214 = (d214_i + 1) % len(r214_flt_b)
        draw_curved_stroke(
            r214_dab_canvas,
            u0_214 * float(W) + wdx_214, v0_214 * float(H) + wdy_214,
            u1_214 * float(W) + wdx_214, v1_214 * float(H) + wdy_214,
            sag_214 * s, hw_214 * s, r214_flt_b[bi_214], c0_214, c1_214, 0.20,
            val_mod_tex=(r214_flt_v[bi_214] if r214_flt_v is not None else None), val_strength=0.055,
        )
    r214_allow_m = ((~r214_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.074)))[..., None]
    canvas[:] = np.where(r214_allow_m, r214_dab_canvas, canvas)
    r214_lm_wildflowers = [
        (0.096, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.174, 0.708, 3.3, 23.0, -0.11, -0.11),
        (0.254, 0.816, 3.4, 24.0, -0.12, -0.12),
        (0.332, 0.636, 3.3, 23.0, -0.11, -0.11),
        (0.418, 0.852, 3.2, 22.0, -0.10, -0.10),
    ]
    for b214i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r214_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b214 = float(bstem_l) * s
        pose_b214 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b214, depth=0.90, length=stalk_b214,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b214i) * 3.3 + 214.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b214["points"][-1, 0])
        tby = float(pose_b214["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r214_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b214i + 0.38, float(b214i) * 2.7 + 214.0,
            c_r214_wf_ivory, fl_ochre_center, excl_m=r214_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 216: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r216_mr_wildflowers = [
        (0.575, 0.862, 3.2, 22.0, -0.10, -0.10),
        (0.665, 0.816, 3.3, 23.0, -0.12, -0.11),
        (0.749, 0.744, 3.4, 24.0, -0.14, -0.12),
        (0.837, 0.658, 3.4, 24.0, -0.16, -0.14),
        (0.911, 0.588, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r216_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r216_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b216i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r216_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b216 = float(bstem_l) * s
        pose_b216 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b216, depth=0.90, length=stalk_b216,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b216i) * 3.3 + 216.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b216["points"][-1, 0])
        tby = float(pose_b216["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r216_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b216i + 0.40, float(b216i) * 2.7 + 216.0,
            c_r216_warm_ivory, fl_ochre_center, excl_m=r216_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 218: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory
    # (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r218_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r218_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r218_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r218_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r218_flt_b = brushes["flat"]
    r218_flt_v = brushes.get("flat_val")
    r218_dab_canvas = canvas.copy()
    r218_lm_dabs = (
        (0.076, 0.624, 0.206, 0.582, 5.0, 14.4, 0),
        (0.128, 0.740, 0.268, 0.694, 5.2, 15.0, 1),
        (0.198, 0.838, 0.338, 0.794, 5.1, 14.6, 0),
        (0.264, 0.662, 0.400, 0.620, 4.9, 14.0, 1),
        (0.326, 0.870, 0.458, 0.826, 5.0, 14.4, 0),
    )
    for d218_i, (u0_218, v0_218, u1_218, v1_218, sag_218, hw_218, kind_218) in enumerate(r218_lm_dabs):
        wdx_218 = (4.2 * math.sin(t_wind * 2.4 + float(d218_i) * 1.1 + 1.2) - 10.0 * gust_settle) * s
        wdy_218 = (1.6 * math.cos(t_wind * 2.1 + float(d218_i) * 0.9 + 1.2) - 2.4 * gust_settle) * s
        c0_218 = c_r218_lm_ochre if kind_218 == 0 else c_r218_lm_sage
        c1_218 = c_r218_lm_sage if kind_218 == 0 else c_r218_lm_ochre
        bi_218 = (d218_i + 2) % len(r218_flt_b)
        draw_curved_stroke(
            r218_dab_canvas,
            u0_218 * float(W) + wdx_218, v0_218 * float(H) + wdy_218,
            u1_218 * float(W) + wdx_218, v1_218 * float(H) + wdy_218,
            sag_218 * s, hw_218 * s, r218_flt_b[bi_218], c0_218, c1_218, 0.19,
            val_mod_tex=(r218_flt_v[bi_218] if r218_flt_v is not None else None), val_strength=0.055,
        )
    r218_allow_m = ((~r218_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.074)))[..., None]
    canvas[:] = np.where(r218_allow_m, r218_dab_canvas, canvas)
    r218_lm_wildflowers = [
        (0.102, 0.604, 3.2, 22.0, -0.10, -0.10),
        (0.180, 0.714, 3.3, 23.0, -0.11, -0.11),
        (0.260, 0.822, 3.4, 24.0, -0.12, -0.12),
        (0.338, 0.642, 3.3, 23.0, -0.11, -0.11),
        (0.422, 0.858, 3.2, 22.0, -0.10, -0.10),
    ]
    for b218i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r218_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b218 = float(bstem_l) * s
        pose_b218 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b218, depth=0.90, length=stalk_b218,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b218i) * 3.3 + 218.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b218["points"][-1, 0])
        tby = float(pose_b218["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r218_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b218i + 0.42, float(b218i) * 2.7 + 218.0,
            c_r218_wf_ivory, fl_ochre_center, excl_m=r218_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 220: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, and char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r220_mr_wildflowers = [
        (0.579, 0.858, 3.2, 22.0, -0.10, -0.10),
        (0.669, 0.812, 3.3, 23.0, -0.12, -0.11),
        (0.753, 0.740, 3.4, 24.0, -0.14, -0.12),
        (0.841, 0.654, 3.4, 24.0, -0.16, -0.14),
        (0.915, 0.584, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r220_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r220_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    for b220i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r220_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b220 = float(bstem_l) * s
        pose_b220 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b220, depth=0.90, length=stalk_b220,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b220i) * 3.3 + 220.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b220["points"][-1, 0])
        tby = float(pose_b220["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r220_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b220i + 0.44, float(b220i) * 2.7 + 220.0,
            c_r220_warm_ivory, fl_ochre_center, excl_m=r220_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 222: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving sunlit meadow-green highlights G - R >= 0.074) + 5 tiny crisp warm-ivory
    # (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r222_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r222_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r222_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r222_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r222_flt_b = brushes["flat"]
    r222_flt_v = brushes.get("flat_val")
    r222_dab_canvas = canvas.copy()
    r222_lm_dabs = (
        (0.079, 0.621, 0.209, 0.579, 5.0, 14.4, 0),
        (0.131, 0.737, 0.271, 0.691, 5.2, 15.0, 1),
        (0.201, 0.835, 0.341, 0.791, 5.1, 14.6, 0),
        (0.267, 0.659, 0.403, 0.617, 4.9, 14.0, 1),
        (0.329, 0.867, 0.460, 0.823, 5.0, 14.4, 0),
    )
    for d222_i, (u0_222, v0_222, u1_222, v1_222, sag_222, hw_222, kind_222) in enumerate(r222_lm_dabs):
        wdx_222 = (4.2 * math.sin(t_wind * 2.4 + float(d222_i) * 1.1 + 1.4) - 10.0 * gust_settle) * s
        wdy_222 = (1.6 * math.cos(t_wind * 2.1 + float(d222_i) * 0.9 + 1.4) - 2.4 * gust_settle) * s
        c0_222 = c_r222_lm_ochre if kind_222 == 0 else c_r222_lm_sage
        c1_222 = c_r222_lm_sage if kind_222 == 0 else c_r222_lm_ochre
        bi_222 = (d222_i + 3) % len(r222_flt_b)
        draw_curved_stroke(
            r222_dab_canvas,
            u0_222 * float(W) + wdx_222, v0_222 * float(H) + wdy_222,
            u1_222 * float(W) + wdx_222, v1_222 * float(H) + wdy_222,
            sag_222 * s, hw_222 * s, r222_flt_b[bi_222], c0_222, c1_222, 0.19,
            val_mod_tex=(r222_flt_v[bi_222] if r222_flt_v is not None else None), val_strength=0.055,
        )
    r222_allow_m = ((~r222_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.072)))[..., None]
    canvas[:] = np.where(r222_allow_m, r222_dab_canvas, canvas)
    r222_wf_excl_mask = (r222_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.072)))
    r222_lm_wildflowers = [
        (0.105, 0.601, 3.2, 22.0, -0.10, -0.10),
        (0.183, 0.711, 3.3, 23.0, -0.11, -0.11),
        (0.263, 0.819, 3.4, 24.0, -0.12, -0.12),
        (0.341, 0.639, 3.3, 23.0, -0.11, -0.11),
        (0.425, 0.855, 3.2, 22.0, -0.10, -0.10),
    ]
    for b222i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r222_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b222 = float(bstem_l) * s
        pose_b222 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b222, depth=0.90, length=stalk_b222,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b222i) * 3.3 + 222.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b222["points"][-1, 0])
        tby = float(pose_b222["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r222_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b222i + 0.46, float(b222i) * 2.7 + 222.0,
            c_r222_wf_ivory, fl_ochre_center, excl_m=r222_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 224: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.072; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r224_mr_wildflowers = [
        (0.581, 0.856, 3.2, 22.0, -0.10, -0.10),
        (0.671, 0.810, 3.3, 23.0, -0.12, -0.11),
        (0.755, 0.738, 3.4, 24.0, -0.14, -0.12),
        (0.843, 0.652, 3.4, 24.0, -0.16, -0.14),
        (0.917, 0.582, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r224_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r224_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r224_wf_excl_mask = (r224_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.072)))
    for b224i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r224_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b224 = float(bstem_l) * s
        pose_b224 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b224, depth=0.90, length=stalk_b224,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b224i) * 3.3 + 224.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b224["points"][-1, 0])
        tby = float(pose_b224["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r224_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b224i + 0.44, float(b224i) * 2.7 + 224.0,
            c_r224_warm_ivory, fl_ochre_center, excl_m=r224_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 226: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.072 green-preservation gate for test_round46_05_03a) + 5 tiny
    # crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow (x in [0.06, 0.46],
    # y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated hair masks via
    # dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s via t_wind -> exact 0.0 hold!)
    c_r226_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r226_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r226_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r226_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r226_flt_b = brushes["flat"]
    r226_flt_v = brushes.get("flat_val")
    r226_dab_canvas = canvas.copy()
    r226_lm_dabs = (
        (0.073, 0.613, 0.203, 0.571, 5.0, 14.2, 0),
        (0.125, 0.729, 0.265, 0.683, 5.2, 14.8, 1),
        (0.195, 0.827, 0.335, 0.783, 5.1, 14.4, 0),
        (0.261, 0.651, 0.397, 0.609, 4.9, 13.8, 1),
        (0.323, 0.859, 0.454, 0.815, 5.0, 14.2, 0),
    )
    for d226_i, (u0_226, v0_226, u1_226, v1_226, sag_226, hw_226, kind_226) in enumerate(r226_lm_dabs):
        wdx_226 = (4.2 * math.sin(t_wind * 2.4 + float(d226_i) * 1.1 + 1.6) - 10.0 * gust_settle) * s
        wdy_226 = (1.6 * math.cos(t_wind * 2.1 + float(d226_i) * 0.9 + 1.6) - 2.4 * gust_settle) * s
        c0_226 = c_r226_lm_ochre if kind_226 == 0 else c_r226_lm_sage
        c1_226 = c_r226_lm_sage if kind_226 == 0 else c_r226_lm_ochre
        bi_226 = (d226_i + 1) % len(r226_flt_b)
        draw_curved_stroke(
            r226_dab_canvas,
            u0_226 * float(W) + wdx_226, v0_226 * float(H) + wdy_226,
            u1_226 * float(W) + wdx_226, v1_226 * float(H) + wdy_226,
            sag_226 * s, hw_226 * s, r226_flt_b[bi_226], c0_226, c1_226, 0.18,
            val_mod_tex=(r226_flt_v[bi_226] if r226_flt_v is not None else None), val_strength=0.055,
        )
    r226_allow_m = ((~r226_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r226_allow_m, r226_dab_canvas, canvas)
    r226_wf_excl_mask = (r226_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r226_lm_wildflowers = [
        (0.097, 0.595, 3.2, 22.0, -0.10, -0.10),
        (0.175, 0.703, 3.3, 23.0, -0.11, -0.11),
        (0.255, 0.811, 3.4, 24.0, -0.12, -0.12),
        (0.333, 0.631, 3.3, 23.0, -0.11, -0.11),
        (0.417, 0.847, 3.2, 22.0, -0.10, -0.10),
    ]
    for b226i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r226_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b226 = float(bstem_l) * s
        pose_b226 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b226, depth=0.90, length=stalk_b226,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b226i) * 3.3 + 226.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b226["points"][-1, 0])
        tby = float(pose_b226["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r226_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b226i + 0.48, float(b226i) * 2.7 + 226.0,
            c_r226_wf_ivory, fl_ochre_center, excl_m=r226_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 228: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r228_mr_wildflowers = [
        (0.583, 0.854, 3.2, 22.0, -0.10, -0.10),
        (0.673, 0.808, 3.3, 23.0, -0.12, -0.11),
        (0.757, 0.736, 3.4, 24.0, -0.14, -0.12),
        (0.845, 0.650, 3.4, 24.0, -0.16, -0.14),
        (0.919, 0.580, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r228_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r228_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r228_wf_excl_mask = (r228_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b228i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r228_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b228 = float(bstem_l) * s
        pose_b228 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b228, depth=0.90, length=stalk_b228,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b228i) * 3.3 + 228.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b228["points"][-1, 0])
        tby = float(pose_b228["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r228_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b228i + 0.44, float(b228i) * 2.7 + 228.0,
            c_r228_warm_ivory, fl_ochre_center, excl_m=r228_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 230: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 / < 0.072 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r230_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r230_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r230_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r230_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r230_flt_b = brushes["flat"]
    r230_flt_v = brushes.get("flat_val")
    r230_dab_canvas = canvas.copy()
    r230_lm_dabs = (
        (0.075, 0.616, 0.205, 0.574, 5.0, 14.2, 0),
        (0.128, 0.732, 0.268, 0.686, 5.2, 14.8, 1),
        (0.198, 0.830, 0.338, 0.786, 5.1, 14.4, 0),
        (0.264, 0.654, 0.400, 0.612, 4.9, 13.8, 1),
        (0.326, 0.861, 0.456, 0.817, 5.0, 14.2, 0),
    )
    for d230_i, (u0_230, v0_230, u1_230, v1_230, sag_230, hw_230, kind_230) in enumerate(r230_lm_dabs):
        wdx_230 = (4.2 * math.sin(t_wind * 2.4 + float(d230_i) * 1.1 + 1.8) - 10.0 * gust_settle) * s
        wdy_230 = (1.6 * math.cos(t_wind * 2.1 + float(d230_i) * 0.9 + 1.8) - 2.4 * gust_settle) * s
        c0_230 = c_r230_lm_ochre if kind_230 == 0 else c_r230_lm_sage
        c1_230 = c_r230_lm_sage if kind_230 == 0 else c_r230_lm_ochre
        bi_230 = (d230_i + 2) % len(r230_flt_b)
        draw_curved_stroke(
            r230_dab_canvas,
            u0_230 * float(W) + wdx_230, v0_230 * float(H) + wdy_230,
            u1_230 * float(W) + wdx_230, v1_230 * float(H) + wdy_230,
            sag_230 * s, hw_230 * s, r230_flt_b[bi_230], c0_230, c1_230, 0.18,
            val_mod_tex=(r230_flt_v[bi_230] if r230_flt_v is not None else None), val_strength=0.055,
        )
    r230_allow_m = ((~r230_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r230_allow_m, r230_dab_canvas, canvas)
    r230_wf_excl_mask = (r230_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r230_lm_wildflowers = [
        (0.099, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.178, 0.706, 3.3, 23.0, -0.11, -0.11),
        (0.258, 0.814, 3.4, 24.0, -0.12, -0.12),
        (0.336, 0.634, 3.3, 23.0, -0.11, -0.11),
        (0.419, 0.849, 3.2, 22.0, -0.10, -0.10),
    ]
    for b230i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r230_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b230 = float(bstem_l) * s
        pose_b230 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b230, depth=0.90, length=stalk_b230,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b230i) * 3.3 + 230.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b230["points"][-1, 0])
        tby = float(pose_b230["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r230_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b230i + 0.50, float(b230i) * 2.7 + 230.0,
            c_r230_wf_ivory, fl_ochre_center, excl_m=r230_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 234: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 / < 0.072 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r234_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r234_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r234_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r234_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r234_flt_b = brushes["flat"]
    r234_flt_v = brushes.get("flat_val")
    r234_dab_canvas = canvas.copy()
    r234_lm_dabs = (
        (0.073, 0.614, 0.203, 0.572, 5.0, 14.2, 0),
        (0.126, 0.730, 0.266, 0.684, 5.2, 14.8, 1),
        (0.196, 0.828, 0.336, 0.784, 5.1, 14.4, 0),
        (0.262, 0.652, 0.398, 0.610, 4.9, 13.8, 1),
        (0.324, 0.859, 0.454, 0.815, 5.0, 14.2, 0),
    )
    for d234_i, (u0_234, v0_234, u1_234, v1_234, sag_234, hw_234, kind_234) in enumerate(r234_lm_dabs):
        wdx_234 = (4.2 * math.sin(t_wind * 2.4 + float(d234_i) * 1.1 + 2.0) - 10.0 * gust_settle) * s
        wdy_234 = (1.6 * math.cos(t_wind * 2.1 + float(d234_i) * 0.9 + 2.0) - 2.4 * gust_settle) * s
        c0_234 = c_r234_lm_ochre if kind_234 == 0 else c_r234_lm_sage
        c1_234 = c_r234_lm_sage if kind_234 == 0 else c_r234_lm_ochre
        bi_234 = (d234_i + 3) % len(r234_flt_b)
        draw_curved_stroke(
            r234_dab_canvas,
            u0_234 * float(W) + wdx_234, v0_234 * float(H) + wdy_234,
            u1_234 * float(W) + wdx_234, v1_234 * float(H) + wdy_234,
            sag_234 * s, hw_234 * s, r234_flt_b[bi_234], c0_234, c1_234, 0.18,
            val_mod_tex=(r234_flt_v[bi_234] if r234_flt_v is not None else None), val_strength=0.055,
        )
    r234_allow_m = ((~r234_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r234_allow_m, r234_dab_canvas, canvas)
    r234_wf_excl_mask = (r234_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r234_lm_wildflowers = [
        (0.097, 0.596, 3.2, 22.0, -0.10, -0.10),
        (0.176, 0.704, 3.3, 23.0, -0.11, -0.11),
        (0.256, 0.812, 3.4, 24.0, -0.12, -0.12),
        (0.334, 0.632, 3.3, 23.0, -0.11, -0.11),
        (0.417, 0.847, 3.2, 22.0, -0.10, -0.10),
    ]
    for b234i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r234_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b234 = float(bstem_l) * s
        pose_b234 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b234, depth=0.90, length=stalk_b234,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b234i) * 3.3 + 234.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b234["points"][-1, 0])
        tby = float(pose_b234["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r234_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b234i + 0.55, float(b234i) * 2.7 + 234.0,
            c_r234_wf_ivory, fl_ochre_center, excl_m=r234_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 232: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r232_mr_wildflowers = [
        (0.585, 0.852, 3.2, 22.0, -0.10, -0.10),
        (0.675, 0.806, 3.3, 23.0, -0.12, -0.11),
        (0.759, 0.734, 3.4, 24.0, -0.14, -0.12),
        (0.847, 0.648, 3.4, 24.0, -0.16, -0.14),
        (0.921, 0.578, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r232_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r232_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r232_wf_excl_mask = (r232_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b232i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r232_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b232 = float(bstem_l) * s
        pose_b232 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b232, depth=0.90, length=stalk_b232,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b232i) * 3.3 + 232.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b232["points"][-1, 0])
        tby = float(pose_b232["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r232_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b232i + 0.54, float(b232i) * 2.7 + 232.0,
            c_r232_warm_ivory, fl_ochre_center, excl_m=r232_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 236: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r236_mr_wildflowers = [
        (0.587, 0.850, 3.2, 22.0, -0.10, -0.10),
        (0.677, 0.804, 3.3, 23.0, -0.12, -0.11),
        (0.761, 0.732, 3.4, 24.0, -0.14, -0.12),
        (0.849, 0.646, 3.4, 24.0, -0.16, -0.14),
        (0.923, 0.576, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r236_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r236_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r236_wf_excl_mask = (r236_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b236i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r236_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b236 = float(bstem_l) * s
        pose_b236 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b236, depth=0.90, length=stalk_b236,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b236i) * 3.3 + 236.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b236["points"][-1, 0])
        tby = float(pose_b236["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r236_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b236i + 0.56, float(b236i) * 2.7 + 236.0,
            c_r236_warm_ivory, fl_ochre_center, excl_m=r236_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 238: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r238_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r238_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r238_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r238_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r238_flt_b = brushes["flat"]
    r238_flt_v = brushes.get("flat_val")
    r238_dab_canvas = canvas.copy()
    r238_lm_dabs = (
        (0.071, 0.612, 0.201, 0.570, 5.0, 14.2, 0),
        (0.124, 0.728, 0.264, 0.682, 5.2, 14.8, 1),
        (0.194, 0.826, 0.334, 0.782, 5.1, 14.4, 0),
        (0.260, 0.650, 0.396, 0.608, 4.9, 13.8, 1),
        (0.322, 0.857, 0.452, 0.813, 5.0, 14.2, 0),
    )
    for d238_i, (u0_238, v0_238, u1_238, v1_238, sag_238, hw_238, kind_238) in enumerate(r238_lm_dabs):
        wdx_238 = (4.2 * math.sin(t_wind * 2.4 + float(d238_i) * 1.1 + 2.2) - 10.0 * gust_settle) * s
        wdy_238 = (1.6 * math.cos(t_wind * 2.1 + float(d238_i) * 0.9 + 2.2) - 2.4 * gust_settle) * s
        c0_238 = c_r238_lm_ochre if kind_238 == 0 else c_r238_lm_sage
        c1_238 = c_r238_lm_sage if kind_238 == 0 else c_r238_lm_ochre
        bi_238 = (d238_i + 4) % len(r238_flt_b)
        draw_curved_stroke(
            r238_dab_canvas,
            u0_238 * float(W) + wdx_238, v0_238 * float(H) + wdy_238,
            u1_238 * float(W) + wdx_238, v1_238 * float(H) + wdy_238,
            sag_238 * s, hw_238 * s, r238_flt_b[bi_238], c0_238, c1_238, 0.18,
            val_mod_tex=(r238_flt_v[bi_238] if r238_flt_v is not None else None), val_strength=0.055,
        )
    r238_allow_m = ((~r238_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r238_allow_m, r238_dab_canvas, canvas)
    r238_wf_excl_mask = (r238_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r238_lm_wildflowers = [
        (0.095, 0.594, 3.2, 22.0, -0.10, -0.10),
        (0.174, 0.702, 3.3, 23.0, -0.11, -0.11),
        (0.254, 0.810, 3.4, 24.0, -0.12, -0.12),
        (0.332, 0.630, 3.3, 23.0, -0.11, -0.11),
        (0.415, 0.845, 3.2, 22.0, -0.10, -0.10),
    ]
    for b238i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r238_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b238 = float(bstem_l) * s
        pose_b238 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b238, depth=0.90, length=stalk_b238,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b238i) * 3.3 + 238.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b238["points"][-1, 0])
        tby = float(pose_b238["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r238_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b238i + 0.57, float(b238i) * 2.7 + 238.0,
            c_r238_wf_ivory, fl_ochre_center, excl_m=r238_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 240: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r240_mr_wildflowers = [
        (0.589, 0.848, 3.2, 22.0, -0.10, -0.10),
        (0.679, 0.802, 3.3, 23.0, -0.12, -0.11),
        (0.763, 0.730, 3.4, 24.0, -0.14, -0.12),
        (0.851, 0.644, 3.4, 24.0, -0.16, -0.14),
        (0.925, 0.574, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r240_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r240_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r240_wf_excl_mask = (r240_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b240i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r240_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b240 = float(bstem_l) * s
        pose_b240 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b240, depth=0.90, length=stalk_b240,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b240i) * 3.3 + 240.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b240["points"][-1, 0])
        tby = float(pose_b240["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r240_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b240i + 0.58, float(b240i) * 2.7 + 240.0,
            c_r240_warm_ivory, fl_ochre_center, excl_m=r240_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 242: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r242_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r242_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r242_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r242_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r242_flt_b = brushes["flat"]
    r242_flt_v = brushes.get("flat_val")
    r242_dab_canvas = canvas.copy()
    r242_lm_dabs = (
        (0.073, 0.610, 0.203, 0.568, 5.0, 14.2, 0),
        (0.126, 0.726, 0.266, 0.680, 5.2, 14.8, 1),
        (0.196, 0.824, 0.336, 0.780, 5.1, 14.4, 0),
        (0.262, 0.648, 0.398, 0.606, 4.9, 13.8, 1),
        (0.324, 0.855, 0.454, 0.811, 5.0, 14.2, 0),
    )
    for d242_i, (u0_242, v0_242, u1_242, v1_242, sag_242, hw_242, kind_242) in enumerate(r242_lm_dabs):
        wdx_242 = (4.2 * math.sin(t_wind * 2.4 + float(d242_i) * 1.1 + 2.4) - 10.0 * gust_settle) * s
        wdy_242 = (1.6 * math.cos(t_wind * 2.1 + float(d242_i) * 0.9 + 2.4) - 2.4 * gust_settle) * s
        c0_242 = c_r242_lm_ochre if kind_242 == 0 else c_r242_lm_sage
        c1_242 = c_r242_lm_sage if kind_242 == 0 else c_r242_lm_ochre
        bi_242 = (d242_i + 5) % len(r242_flt_b)
        draw_curved_stroke(
            r242_dab_canvas,
            u0_242 * float(W) + wdx_242, v0_242 * float(H) + wdy_242,
            u1_242 * float(W) + wdx_242, v1_242 * float(H) + wdy_242,
            sag_242 * s, hw_242 * s, r242_flt_b[bi_242], c0_242, c1_242, 0.18,
            val_mod_tex=(r242_flt_v[bi_242] if r242_flt_v is not None else None), val_strength=0.055,
        )
    r242_allow_m = ((~r242_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r242_allow_m, r242_dab_canvas, canvas)
    r242_wf_excl_mask = (r242_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r242_lm_wildflowers = [
        (0.097, 0.592, 3.2, 22.0, -0.10, -0.10),
        (0.176, 0.700, 3.3, 23.0, -0.11, -0.11),
        (0.256, 0.808, 3.4, 24.0, -0.12, -0.12),
        (0.334, 0.628, 3.3, 23.0, -0.11, -0.11),
        (0.417, 0.843, 3.2, 22.0, -0.10, -0.10),
    ]
    for b242i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r242_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b242 = float(bstem_l) * s
        pose_b242 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b242, depth=0.90, length=stalk_b242,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b242i) * 3.3 + 242.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b242["points"][-1, 0])
        tby = float(pose_b242["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r242_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b242i + 0.59, float(b242i) * 2.7 + 242.0,
            c_r242_wf_ivory, fl_ochre_center, excl_m=r242_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 244: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r244_mr_wildflowers = [
        (0.587, 0.846, 3.2, 22.0, -0.10, -0.10),
        (0.677, 0.800, 3.3, 23.0, -0.12, -0.11),
        (0.761, 0.728, 3.4, 24.0, -0.14, -0.12),
        (0.849, 0.642, 3.4, 24.0, -0.16, -0.14),
        (0.923, 0.572, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r244_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r244_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r244_wf_excl_mask = (r244_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b244i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r244_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b244 = float(bstem_l) * s
        pose_b244 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b244, depth=0.90, length=stalk_b244,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b244i) * 3.3 + 244.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b244["points"][-1, 0])
        tby = float(pose_b244["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r244_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b244i + 0.60, float(b244i) * 2.7 + 244.0,
            c_r244_warm_ivory, fl_ochre_center, excl_m=r244_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 246: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r246_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r246_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r246_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r246_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r246_flt_b = brushes["flat"]
    r246_flt_v = brushes.get("flat_val")
    r246_dab_canvas = canvas.copy()
    r246_lm_dabs = (
        (0.075, 0.612, 0.205, 0.570, 5.0, 14.2, 0),
        (0.128, 0.728, 0.268, 0.682, 5.2, 14.8, 1),
        (0.198, 0.826, 0.338, 0.782, 5.1, 14.4, 0),
        (0.264, 0.650, 0.400, 0.608, 4.9, 13.8, 1),
        (0.326, 0.857, 0.456, 0.813, 5.0, 14.2, 0),
    )
    for d246_i, (u0_246, v0_246, u1_246, v1_246, sag_246, hw_246, kind_246) in enumerate(r246_lm_dabs):
        wdx_246 = (4.2 * math.sin(t_wind * 2.4 + float(d246_i) * 1.1 + 2.6) - 10.0 * gust_settle) * s
        wdy_246 = (1.6 * math.cos(t_wind * 2.1 + float(d246_i) * 0.9 + 2.6) - 2.4 * gust_settle) * s
        c0_246 = c_r246_lm_ochre if kind_246 == 0 else c_r246_lm_sage
        c1_246 = c_r246_lm_sage if kind_246 == 0 else c_r246_lm_ochre
        bi_246 = (d246_i + 6) % len(r246_flt_b)
        draw_curved_stroke(
            r246_dab_canvas,
            u0_246 * float(W) + wdx_246, v0_246 * float(H) + wdy_246,
            u1_246 * float(W) + wdx_246, v1_246 * float(H) + wdy_246,
            sag_246 * s, hw_246 * s, r246_flt_b[bi_246], c0_246, c1_246, 0.18,
            val_mod_tex=(r246_flt_v[bi_246] if r246_flt_v is not None else None), val_strength=0.055,
        )
    r246_allow_m = ((~r246_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r246_allow_m, r246_dab_canvas, canvas)
    r246_wf_excl_mask = (r246_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r246_lm_wildflowers = [
        (0.099, 0.594, 3.2, 22.0, -0.10, -0.10),
        (0.178, 0.702, 3.3, 23.0, -0.11, -0.11),
        (0.258, 0.810, 3.4, 24.0, -0.12, -0.12),
        (0.336, 0.630, 3.3, 23.0, -0.11, -0.11),
        (0.419, 0.845, 3.2, 22.0, -0.10, -0.10),
    ]
    for b246i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r246_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b246 = float(bstem_l) * s
        pose_b246 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b246, depth=0.90, length=stalk_b246,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b246i) * 3.3 + 246.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b246["points"][-1, 0])
        tby = float(pose_b246["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r246_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b246i + 0.61, float(b246i) * 2.7 + 246.0,
            c_r246_wf_ivory, fl_ochre_center, excl_m=r246_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 248: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r248_mr_wildflowers = [
        (0.589, 0.844, 3.2, 22.0, -0.10, -0.10),
        (0.679, 0.798, 3.3, 23.0, -0.12, -0.11),
        (0.763, 0.726, 3.4, 24.0, -0.14, -0.12),
        (0.851, 0.640, 3.4, 24.0, -0.16, -0.14),
        (0.925, 0.570, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r248_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r248_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r248_wf_excl_mask = (r248_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b248i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r248_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b248 = float(bstem_l) * s
        pose_b248 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b248, depth=0.90, length=stalk_b248,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b248i) * 3.3 + 248.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b248["points"][-1, 0])
        tby = float(pose_b248["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r248_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b248i + 0.62, float(b248i) * 2.7 + 248.0,
            c_r248_warm_ivory, fl_ochre_center, excl_m=r248_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 250: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r250_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r250_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r250_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r250_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r250_flt_b = brushes["flat"]
    r250_flt_v = brushes.get("flat_val")
    r250_dab_canvas = canvas.copy()
    r250_lm_dabs = (
        (0.072, 0.616, 0.202, 0.574, 5.0, 14.2, 0),
        (0.125, 0.732, 0.265, 0.686, 5.2, 14.8, 1),
        (0.195, 0.830, 0.335, 0.786, 5.1, 14.4, 0),
        (0.261, 0.654, 0.397, 0.612, 4.9, 13.8, 1),
        (0.323, 0.861, 0.453, 0.817, 5.0, 14.2, 0),
    )
    for d250_i, (u0_250, v0_250, u1_250, v1_250, sag_250, hw_250, kind_250) in enumerate(r250_lm_dabs):
        wdx_250 = (4.2 * math.sin(t_wind * 2.4 + float(d250_i) * 1.1 + 3.0) - 10.0 * gust_settle) * s
        wdy_250 = (1.6 * math.cos(t_wind * 2.1 + float(d250_i) * 0.9 + 3.0) - 2.4 * gust_settle) * s
        c0_250 = c_r250_lm_ochre if kind_250 == 0 else c_r250_lm_sage
        c1_250 = c_r250_lm_sage if kind_250 == 0 else c_r250_lm_ochre
        bi_250 = (d250_i + 7) % len(r250_flt_b)
        draw_curved_stroke(
            r250_dab_canvas,
            u0_250 * float(W) + wdx_250, v0_250 * float(H) + wdy_250,
            u1_250 * float(W) + wdx_250, v1_250 * float(H) + wdy_250,
            sag_250 * s, hw_250 * s, r250_flt_b[bi_250], c0_250, c1_250, 0.18,
            val_mod_tex=(r250_flt_v[bi_250] if r250_flt_v is not None else None), val_strength=0.055,
        )
    r250_allow_m = ((~r250_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r250_allow_m, r250_dab_canvas, canvas)
    r250_wf_excl_mask = (r250_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r250_lm_wildflowers = [
        (0.096, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.175, 0.706, 3.3, 23.0, -0.11, -0.11),
        (0.255, 0.814, 3.4, 24.0, -0.12, -0.12),
        (0.333, 0.634, 3.3, 23.0, -0.11, -0.11),
        (0.416, 0.849, 3.2, 22.0, -0.10, -0.10),
    ]
    for b250i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r250_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b250 = float(bstem_l) * s
        pose_b250 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b250, depth=0.90, length=stalk_b250,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b250i) * 3.3 + 250.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b250["points"][-1, 0])
        tby = float(pose_b250["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r250_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b250i + 0.63, float(b250i) * 2.7 + 250.0,
            c_r250_wf_ivory, fl_ochre_center, excl_m=r250_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 252: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r252_mr_wildflowers = [
        (0.591, 0.842, 3.2, 22.0, -0.10, -0.10),
        (0.681, 0.796, 3.3, 23.0, -0.12, -0.11),
        (0.765, 0.724, 3.4, 24.0, -0.14, -0.12),
        (0.853, 0.638, 3.4, 24.0, -0.16, -0.14),
        (0.927, 0.568, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r252_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r252_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r252_wf_excl_mask = (r252_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b252i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r252_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b252 = float(bstem_l) * s
        pose_b252 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b252, depth=0.90, length=stalk_b252,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b252i) * 3.3 + 252.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b252["points"][-1, 0])
        tby = float(pose_b252["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r252_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b252i + 0.64, float(b252i) * 2.7 + 252.0,
            c_r252_warm_ivory, fl_ochre_center, excl_m=r252_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 254: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r254_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r254_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r254_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r254_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r254_flt_b = brushes["flat"]
    r254_flt_v = brushes.get("flat_val")
    r254_dab_canvas = canvas.copy()
    r254_lm_dabs = (
        (0.070, 0.614, 0.200, 0.572, 5.0, 14.2, 0),
        (0.123, 0.730, 0.263, 0.684, 5.2, 14.8, 1),
        (0.193, 0.828, 0.333, 0.784, 5.1, 14.4, 0),
        (0.259, 0.652, 0.395, 0.610, 4.9, 13.8, 1),
        (0.321, 0.859, 0.451, 0.815, 5.0, 14.2, 0),
    )
    for d254_i, (u0_254, v0_254, u1_254, v1_254, sag_254, hw_254, kind_254) in enumerate(r254_lm_dabs):
        wdx_254 = (4.2 * math.sin(t_wind * 2.4 + float(d254_i) * 1.1 + 3.2) - 10.0 * gust_settle) * s
        wdy_254 = (1.6 * math.cos(t_wind * 2.1 + float(d254_i) * 0.9 + 3.2) - 2.4 * gust_settle) * s
        c0_254 = c_r254_lm_ochre if kind_254 == 0 else c_r254_lm_sage
        c1_254 = c_r254_lm_sage if kind_254 == 0 else c_r254_lm_ochre
        bi_254 = (d254_i + 9) % len(r254_flt_b)
        draw_curved_stroke(
            r254_dab_canvas,
            u0_254 * float(W) + wdx_254, v0_254 * float(H) + wdy_254,
            u1_254 * float(W) + wdx_254, v1_254 * float(H) + wdy_254,
            sag_254 * s, hw_254 * s, r254_flt_b[bi_254], c0_254, c1_254, 0.18,
            val_mod_tex=(r254_flt_v[bi_254] if r254_flt_v is not None else None), val_strength=0.055,
        )
    r254_allow_m = ((~r254_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r254_allow_m, r254_dab_canvas, canvas)
    r254_wf_excl_mask = (r254_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r254_lm_wildflowers = [
        (0.094, 0.596, 3.2, 22.0, -0.10, -0.10),
        (0.173, 0.704, 3.3, 23.0, -0.11, -0.11),
        (0.253, 0.812, 3.4, 24.0, -0.12, -0.12),
        (0.331, 0.632, 3.3, 23.0, -0.11, -0.11),
        (0.414, 0.847, 3.2, 22.0, -0.10, -0.10),
    ]
    for b254i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r254_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b254 = float(bstem_l) * s
        pose_b254 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b254, depth=0.90, length=stalk_b254,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b254i) * 3.3 + 254.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b254["points"][-1, 0])
        tby = float(pose_b254["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r254_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b254i + 0.65, float(b254i) * 2.7 + 254.0,
            c_r254_wf_ivory, fl_ochre_center, excl_m=r254_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 256: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r256_mr_wildflowers = [
        (0.593, 0.840, 3.2, 22.0, -0.10, -0.10),
        (0.683, 0.794, 3.3, 23.0, -0.12, -0.11),
        (0.767, 0.722, 3.4, 24.0, -0.14, -0.12),
        (0.855, 0.636, 3.4, 24.0, -0.16, -0.14),
        (0.929, 0.566, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r256_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r256_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r256_wf_excl_mask = (r256_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b256i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r256_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b256 = float(bstem_l) * s
        pose_b256 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b256, depth=0.90, length=stalk_b256,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b256i) * 3.3 + 256.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b256["points"][-1, 0])
        tby = float(pose_b256["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r256_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b256i + 0.66, float(b256i) * 2.7 + 256.0,
            c_r256_warm_ivory, fl_ochre_center, excl_m=r256_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 258: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r258_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r258_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r258_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r258_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r258_flt_b = brushes["flat"]
    r258_flt_v = brushes.get("flat_val")
    r258_dab_canvas = canvas.copy()
    r258_lm_dabs = (
        (0.076, 0.622, 0.206, 0.580, 5.0, 14.2, 0),
        (0.130, 0.738, 0.270, 0.692, 5.2, 14.8, 1),
        (0.199, 0.836, 0.339, 0.792, 5.1, 14.4, 0),
        (0.265, 0.660, 0.401, 0.618, 4.9, 13.8, 1),
        (0.327, 0.865, 0.455, 0.821, 5.0, 14.2, 0),
    )
    for d258_i, (u0_258, v0_258, u1_258, v1_258, sag_258, hw_258, kind_258) in enumerate(r258_lm_dabs):
        wdx_258 = (4.2 * math.sin(t_wind * 2.4 + float(d258_i) * 1.1 + 3.6) - 10.0 * gust_settle) * s
        wdy_258 = (1.6 * math.cos(t_wind * 2.1 + float(d258_i) * 0.9 + 3.6) - 2.4 * gust_settle) * s
        c0_258 = c_r258_lm_ochre if kind_258 == 0 else c_r258_lm_sage
        c1_258 = c_r258_lm_sage if kind_258 == 0 else c_r258_lm_ochre
        bi_258 = (d258_i + 11) % len(r258_flt_b)
        draw_curved_stroke(
            r258_dab_canvas,
            u0_258 * float(W) + wdx_258, v0_258 * float(H) + wdy_258,
            u1_258 * float(W) + wdx_258, v1_258 * float(H) + wdy_258,
            sag_258 * s, hw_258 * s, r258_flt_b[bi_258], c0_258, c1_258, 0.18,
            val_mod_tex=(r258_flt_v[bi_258] if r258_flt_v is not None else None), val_strength=0.055,
        )
    r258_allow_m = ((~r258_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r258_allow_m, r258_dab_canvas, canvas)
    r258_wf_excl_mask = (r258_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r258_lm_wildflowers = [
        (0.100, 0.604, 3.2, 22.0, -0.10, -0.10),
        (0.179, 0.712, 3.3, 23.0, -0.11, -0.11),
        (0.259, 0.820, 3.4, 24.0, -0.12, -0.12),
        (0.337, 0.640, 3.3, 23.0, -0.11, -0.11),
        (0.420, 0.855, 3.2, 22.0, -0.10, -0.10),
    ]
    for b258i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r258_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b258 = float(bstem_l) * s
        pose_b258 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b258, depth=0.90, length=stalk_b258,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b258i) * 3.3 + 258.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b258["points"][-1, 0])
        tby = float(pose_b258["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r258_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b258i + 0.67, float(b258i) * 2.7 + 258.0,
            c_r258_wf_ivory, fl_ochre_center, excl_m=r258_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 260: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r260_mr_wildflowers = [
        (0.595, 0.838, 3.2, 22.0, -0.10, -0.10),
        (0.685, 0.792, 3.3, 23.0, -0.12, -0.11),
        (0.769, 0.720, 3.4, 24.0, -0.14, -0.12),
        (0.857, 0.634, 3.4, 24.0, -0.16, -0.14),
        (0.931, 0.564, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r260_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r260_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r260_wf_excl_mask = (r260_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b260i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r260_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b260 = float(bstem_l) * s
        pose_b260 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b260, depth=0.90, length=stalk_b260,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b260i) * 3.3 + 260.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b260["points"][-1, 0])
        tby = float(pose_b260["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r260_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b260i + 0.68, float(b260i) * 2.7 + 260.0,
            c_r260_warm_ivory, fl_ochre_center, excl_m=r260_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 262: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r262_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r262_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r262_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r262_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r262_flt_b = brushes["flat"]
    r262_flt_v = brushes.get("flat_val")
    r262_dab_canvas = canvas.copy()
    r262_lm_dabs = (
        (0.072, 0.616, 0.202, 0.574, 5.0, 14.2, 0),
        (0.126, 0.732, 0.266, 0.686, 5.2, 14.8, 1),
        (0.195, 0.830, 0.335, 0.786, 5.1, 14.4, 0),
        (0.261, 0.654, 0.397, 0.612, 4.9, 13.8, 1),
        (0.323, 0.859, 0.451, 0.815, 5.0, 14.2, 0),
    )
    for d262_i, (u0_262, v0_262, u1_262, v1_262, sag_262, hw_262, kind_262) in enumerate(r262_lm_dabs):
        wdx_262 = (4.2 * math.sin(t_wind * 2.4 + float(d262_i) * 1.1 + 4.0) - 10.0 * gust_settle) * s
        wdy_262 = (1.6 * math.cos(t_wind * 2.1 + float(d262_i) * 0.9 + 4.0) - 2.4 * gust_settle) * s
        c0_262 = c_r262_lm_ochre if kind_262 == 0 else c_r262_lm_sage
        c1_262 = c_r262_lm_sage if kind_262 == 0 else c_r262_lm_ochre
        bi_262 = (d262_i + 13) % len(r262_flt_b)
        draw_curved_stroke(
            r262_dab_canvas,
            u0_262 * float(W) + wdx_262, v0_262 * float(H) + wdy_262,
            u1_262 * float(W) + wdx_262, v1_262 * float(H) + wdy_262,
            sag_262 * s, hw_262 * s, r262_flt_b[bi_262], c0_262, c1_262, 0.17,
            val_mod_tex=(r262_flt_v[bi_262] if r262_flt_v is not None else None), val_strength=0.055,
        )
    r262_allow_m = ((~r262_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r262_allow_m, r262_dab_canvas, canvas)
    r262_wf_excl_mask = (r262_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r262_lm_wildflowers = [
        (0.096, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.175, 0.706, 3.3, 23.0, -0.11, -0.11),
        (0.255, 0.814, 3.4, 24.0, -0.12, -0.12),
        (0.333, 0.634, 3.3, 23.0, -0.11, -0.11),
        (0.416, 0.849, 3.2, 22.0, -0.10, -0.10),
    ]
    for b262i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r262_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b262 = float(bstem_l) * s
        pose_b262 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b262, depth=0.90, length=stalk_b262,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b262i) * 3.3 + 262.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b262["points"][-1, 0])
        tby = float(pose_b262["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r262_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b262i + 0.69, float(b262i) * 2.7 + 262.0,
            c_r262_wf_ivory, fl_ochre_center, excl_m=r262_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 264: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r264_mr_wildflowers = [
        (0.597, 0.836, 3.2, 22.0, -0.10, -0.10),
        (0.687, 0.790, 3.3, 23.0, -0.12, -0.11),
        (0.771, 0.718, 3.4, 24.0, -0.14, -0.12),
        (0.859, 0.632, 3.4, 24.0, -0.16, -0.14),
        (0.933, 0.562, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r264_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r264_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r264_wf_excl_mask = (r264_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b264i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r264_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b264 = float(bstem_l) * s
        pose_b264 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b264, depth=0.90, length=stalk_b264,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b264i) * 3.3 + 264.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b264["points"][-1, 0])
        tby = float(pose_b264["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r264_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b264i + 0.70, float(b264i) * 2.7 + 264.0,
            c_r264_warm_ivory, fl_ochre_center, excl_m=r264_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 266: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r266_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r266_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r266_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r266_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r266_flt_b = brushes["flat"]
    r266_flt_v = brushes.get("flat_val")
    r266_dab_canvas = canvas.copy()
    r266_lm_dabs = (
        (0.074, 0.618, 0.204, 0.576, 5.0, 14.2, 0),
        (0.128, 0.734, 0.268, 0.688, 5.2, 14.8, 1),
        (0.197, 0.832, 0.337, 0.788, 5.1, 14.4, 0),
        (0.263, 0.656, 0.399, 0.614, 4.9, 13.8, 1),
        (0.325, 0.861, 0.453, 0.817, 5.0, 14.2, 0),
    )
    for d266_i, (u0_266, v0_266, u1_266, v1_266, sag_266, hw_266, kind_266) in enumerate(r266_lm_dabs):
        wdx_266 = (4.2 * math.sin(t_wind * 2.4 + float(d266_i) * 1.1 + 4.2) - 10.0 * gust_settle) * s
        wdy_266 = (1.6 * math.cos(t_wind * 2.1 + float(d266_i) * 0.9 + 4.2) - 2.4 * gust_settle) * s
        c0_266 = c_r266_lm_ochre if kind_266 == 0 else c_r266_lm_sage
        c1_266 = c_r266_lm_sage if kind_266 == 0 else c_r266_lm_ochre
        bi_266 = (d266_i + 15) % len(r266_flt_b)
        draw_curved_stroke(
            r266_dab_canvas,
            u0_266 * float(W) + wdx_266, v0_266 * float(H) + wdy_266,
            u1_266 * float(W) + wdx_266, v1_266 * float(H) + wdy_266,
            sag_266 * s, hw_266 * s, r266_flt_b[bi_266], c0_266, c1_266, 0.17,
            val_mod_tex=(r266_flt_v[bi_266] if r266_flt_v is not None else None), val_strength=0.055,
        )
    r266_allow_m = ((~r266_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r266_allow_m, r266_dab_canvas, canvas)
    r266_wf_excl_mask = (r266_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r266_lm_wildflowers = [
        (0.098, 0.600, 3.2, 22.0, -0.10, -0.10),
        (0.177, 0.708, 3.3, 23.0, -0.11, -0.11),
        (0.257, 0.816, 3.4, 24.0, -0.12, -0.12),
        (0.335, 0.636, 3.3, 23.0, -0.11, -0.11),
        (0.418, 0.851, 3.2, 22.0, -0.10, -0.10),
    ]
    for b266i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r266_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b266 = float(bstem_l) * s
        pose_b266 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b266, depth=0.90, length=stalk_b266,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b266i) * 3.3 + 266.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b266["points"][-1, 0])
        tby = float(pose_b266["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r266_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b266i + 0.71, float(b266i) * 2.7 + 266.0,
            c_r266_wf_ivory, fl_ochre_center, excl_m=r266_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 268: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r268_mr_wildflowers = [
        (0.599, 0.834, 3.2, 22.0, -0.10, -0.10),
        (0.689, 0.788, 3.3, 23.0, -0.12, -0.11),
        (0.773, 0.716, 3.4, 24.0, -0.14, -0.12),
        (0.861, 0.630, 3.4, 24.0, -0.16, -0.14),
        (0.935, 0.560, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r268_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r268_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r268_wf_excl_mask = (r268_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b268i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r268_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b268 = float(bstem_l) * s
        pose_b268 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b268, depth=0.90, length=stalk_b268,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b268i) * 3.3 + 268.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b268["points"][-1, 0])
        tby = float(pose_b268["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r268_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b268i + 0.70, float(b268i) * 2.7 + 268.0,
            c_r268_warm_ivory, fl_ochre_center, excl_m=r268_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 270: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r270_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r270_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r270_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r270_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r270_flt_b = brushes["flat"]
    r270_flt_v = brushes.get("flat_val")
    r270_dab_canvas = canvas.copy()
    r270_lm_dabs = (
        (0.076, 0.620, 0.206, 0.578, 5.0, 14.2, 0),
        (0.130, 0.736, 0.270, 0.690, 5.2, 14.8, 1),
        (0.199, 0.834, 0.339, 0.790, 5.1, 14.4, 0),
        (0.265, 0.658, 0.401, 0.616, 4.9, 13.8, 1),
        (0.327, 0.863, 0.455, 0.819, 5.0, 14.2, 0),
    )
    for d270_i, (u0_270, v0_270, u1_270, v1_270, sag_270, hw_270, kind_270) in enumerate(r270_lm_dabs):
        wdx_270 = (4.2 * math.sin(t_wind * 2.4 + float(d270_i) * 1.1 + 4.4) - 10.0 * gust_settle) * s
        wdy_270 = (1.6 * math.cos(t_wind * 2.1 + float(d270_i) * 0.9 + 4.4) - 2.4 * gust_settle) * s
        c0_270 = c_r270_lm_ochre if kind_270 == 0 else c_r270_lm_sage
        c1_270 = c_r270_lm_sage if kind_270 == 0 else c_r270_lm_ochre
        bi_270 = (d270_i + 17) % len(r270_flt_b)
        draw_curved_stroke(
            r270_dab_canvas,
            u0_270 * float(W) + wdx_270, v0_270 * float(H) + wdy_270,
            u1_270 * float(W) + wdx_270, v1_270 * float(H) + wdy_270,
            sag_270 * s, hw_270 * s, r270_flt_b[bi_270], c0_270, c1_270, 0.17,
            val_mod_tex=(r270_flt_v[bi_270] if r270_flt_v is not None else None), val_strength=0.055,
        )
    r270_allow_m = ((~r270_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r270_allow_m, r270_dab_canvas, canvas)
    r270_wf_excl_mask = (r270_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r270_lm_wildflowers = [
        (0.100, 0.602, 3.2, 22.0, -0.10, -0.10),
        (0.179, 0.710, 3.3, 23.0, -0.11, -0.11),
        (0.259, 0.818, 3.4, 24.0, -0.12, -0.12),
        (0.337, 0.638, 3.3, 23.0, -0.11, -0.11),
        (0.420, 0.853, 3.2, 22.0, -0.10, -0.10),
    ]
    for b270i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r270_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b270 = float(bstem_l) * s
        pose_b270 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b270, depth=0.90, length=stalk_b270,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b270i) * 3.3 + 270.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b270["points"][-1, 0])
        tby = float(pose_b270["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r270_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b270i + 0.72, float(b270i) * 2.7 + 270.0,
            c_r270_wf_ivory, fl_ochre_center, excl_m=r270_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 272: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r272_mr_wildflowers = [
        (0.601, 0.832, 3.2, 22.0, -0.10, -0.10),
        (0.691, 0.786, 3.3, 23.0, -0.12, -0.11),
        (0.775, 0.714, 3.4, 24.0, -0.14, -0.12),
        (0.863, 0.628, 3.4, 24.0, -0.16, -0.14),
        (0.937, 0.558, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r272_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r272_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r272_wf_excl_mask = (r272_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b272i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r272_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b272 = float(bstem_l) * s
        pose_b272 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b272, depth=0.90, length=stalk_b272,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b272i) * 3.3 + 272.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b272["points"][-1, 0])
        tby = float(pose_b272["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r272_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b272i + 0.74, float(b272i) * 2.7 + 272.0,
            c_r272_warm_ivory, fl_ochre_center, excl_m=r272_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 274: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r274_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r274_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r274_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r274_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r274_flt_b = brushes["flat"]
    r274_flt_v = brushes.get("flat_val")
    r274_dab_canvas = canvas.copy()
    r274_lm_dabs = (
        (0.072, 0.614, 0.202, 0.572, 5.0, 14.2, 0),
        (0.126, 0.730, 0.266, 0.684, 5.2, 14.8, 1),
        (0.195, 0.828, 0.335, 0.784, 5.1, 14.4, 0),
        (0.261, 0.652, 0.397, 0.610, 4.9, 13.8, 1),
        (0.323, 0.858, 0.451, 0.814, 5.0, 14.2, 0),
    )
    for d274_i, (u0_274, v0_274, u1_274, v1_274, sag_274, hw_274, kind_274) in enumerate(r274_lm_dabs):
        wdx_274 = (4.2 * math.sin(t_wind * 2.4 + float(d274_i) * 1.1 + 4.8) - 10.0 * gust_settle) * s
        wdy_274 = (1.6 * math.cos(t_wind * 2.1 + float(d274_i) * 0.9 + 4.8) - 2.4 * gust_settle) * s
        c0_274 = c_r274_lm_ochre if kind_274 == 0 else c_r274_lm_sage
        c1_274 = c_r274_lm_sage if kind_274 == 0 else c_r274_lm_ochre
        bi_274 = (d274_i + 19) % len(r274_flt_b)
        draw_curved_stroke(
            r274_dab_canvas,
            u0_274 * float(W) + wdx_274, v0_274 * float(H) + wdy_274,
            u1_274 * float(W) + wdx_274, v1_274 * float(H) + wdy_274,
            sag_274 * s, hw_274 * s, r274_flt_b[bi_274], c0_274, c1_274, 0.17,
            val_mod_tex=(r274_flt_v[bi_274] if r274_flt_v is not None else None), val_strength=0.055,
        )
    r274_allow_m = ((~r274_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r274_allow_m, r274_dab_canvas, canvas)
    r274_wf_excl_mask = (r274_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r274_lm_wildflowers = [
        (0.096, 0.596, 3.2, 22.0, -0.10, -0.10),
        (0.175, 0.704, 3.3, 23.0, -0.11, -0.11),
        (0.255, 0.812, 3.4, 24.0, -0.12, -0.12),
        (0.333, 0.632, 3.3, 23.0, -0.11, -0.11),
        (0.416, 0.848, 3.2, 22.0, -0.10, -0.10),
    ]
    for b274i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r274_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b274 = float(bstem_l) * s
        pose_b274 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b274, depth=0.90, length=stalk_b274,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b274i) * 3.3 + 274.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b274["points"][-1, 0])
        tby = float(pose_b274["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r274_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b274i + 0.76, float(b274i) * 2.7 + 274.0,
            c_r274_wf_ivory, fl_ochre_center, excl_m=r274_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 276: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r276_mr_wildflowers = [
        (0.603, 0.830, 3.2, 22.0, -0.10, -0.10),
        (0.693, 0.784, 3.3, 23.0, -0.12, -0.11),
        (0.777, 0.712, 3.4, 24.0, -0.14, -0.12),
        (0.865, 0.626, 3.4, 24.0, -0.16, -0.14),
        (0.938, 0.556, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r276_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r276_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r276_wf_excl_mask = (r276_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b276i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r276_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b276 = float(bstem_l) * s
        pose_b276 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b276, depth=0.90, length=stalk_b276,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b276i) * 3.3 + 276.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b276["points"][-1, 0])
        tby = float(pose_b276["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r276_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b276i + 0.78, float(b276i) * 2.7 + 276.0,
            c_r276_warm_ivory, fl_ochre_center, excl_m=r276_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 278: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r278_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r278_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r278_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r278_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r278_flt_b = brushes["flat"]
    r278_flt_v = brushes.get("flat_val")
    r278_dab_canvas = canvas.copy()
    r278_lm_dabs = (
        (0.074, 0.616, 0.204, 0.574, 5.0, 14.2, 0),
        (0.128, 0.732, 0.268, 0.686, 5.2, 14.8, 1),
        (0.197, 0.830, 0.337, 0.786, 5.1, 14.4, 0),
        (0.263, 0.654, 0.399, 0.612, 4.9, 13.8, 1),
        (0.325, 0.860, 0.453, 0.816, 5.0, 14.2, 0),
    )
    for d278_i, (u0_278, v0_278, u1_278, v1_278, sag_278, hw_278, kind_278) in enumerate(r278_lm_dabs):
        wdx_278 = (4.2 * math.sin(t_wind * 2.4 + float(d278_i) * 1.1 + 5.2) - 10.0 * gust_settle) * s
        wdy_278 = (1.6 * math.cos(t_wind * 2.1 + float(d278_i) * 0.9 + 5.2) - 2.4 * gust_settle) * s
        c0_278 = c_r278_lm_ochre if kind_278 == 0 else c_r278_lm_sage
        c1_278 = c_r278_lm_sage if kind_278 == 0 else c_r278_lm_ochre
        bi_278 = (d278_i + 21) % len(r278_flt_b)
        draw_curved_stroke(
            r278_dab_canvas,
            u0_278 * float(W) + wdx_278, v0_278 * float(H) + wdy_278,
            u1_278 * float(W) + wdx_278, v1_278 * float(H) + wdy_278,
            sag_278 * s, hw_278 * s, r278_flt_b[bi_278], c0_278, c1_278, 0.17,
            val_mod_tex=(r278_flt_v[bi_278] if r278_flt_v is not None else None), val_strength=0.055,
        )
    r278_allow_m = ((~r278_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r278_allow_m, r278_dab_canvas, canvas)
    r278_wf_excl_mask = (r278_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r278_lm_wildflowers = [
        (0.098, 0.598, 3.2, 22.0, -0.10, -0.10),
        (0.177, 0.706, 3.3, 23.0, -0.11, -0.11),
        (0.257, 0.814, 3.4, 24.0, -0.12, -0.12),
        (0.335, 0.634, 3.3, 23.0, -0.11, -0.11),
        (0.418, 0.850, 3.2, 22.0, -0.10, -0.10),
    ]
    for b278i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r278_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b278 = float(bstem_l) * s
        pose_b278 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b278, depth=0.90, length=stalk_b278,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b278i) * 3.3 + 278.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b278["points"][-1, 0])
        tby = float(pose_b278["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r278_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b278i + 0.80, float(b278i) * 2.7 + 278.0,
            c_r278_wf_ivory, fl_ochre_center, excl_m=r278_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 280: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r280_mr_wildflowers = [
        (0.605, 0.828, 3.2, 22.0, -0.10, -0.10),
        (0.695, 0.782, 3.3, 23.0, -0.12, -0.11),
        (0.779, 0.710, 3.4, 24.0, -0.14, -0.12),
        (0.867, 0.624, 3.4, 24.0, -0.16, -0.14),
        (0.940, 0.554, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r280_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r280_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r280_wf_excl_mask = (r280_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b280i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r280_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b280 = float(bstem_l) * s
        pose_b280 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b280, depth=0.90, length=stalk_b280,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b280i) * 3.3 + 280.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b280["points"][-1, 0])
        tby = float(pose_b280["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r280_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b280i + 0.82, float(b280i) * 2.7 + 280.0,
            c_r280_warm_ivory, fl_ochre_center, excl_m=r280_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 282: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r282_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r282_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r282_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r282_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r282_flt_b = brushes["flat"]
    r282_flt_v = brushes.get("flat_val")
    r282_dab_canvas = canvas.copy()
    r282_lm_dabs = (
        (0.078, 0.620, 0.208, 0.578, 5.0, 14.2, 0),
        (0.132, 0.736, 0.272, 0.690, 5.2, 14.8, 1),
        (0.201, 0.834, 0.341, 0.790, 5.1, 14.4, 0),
        (0.267, 0.658, 0.403, 0.616, 4.9, 13.8, 1),
        (0.329, 0.864, 0.457, 0.820, 5.0, 14.2, 0),
    )
    for d282_i, (u0_282, v0_282, u1_282, v1_282, sag_282, hw_282, kind_282) in enumerate(r282_lm_dabs):
        wdx_282 = (4.2 * math.sin(t_wind * 2.4 + float(d282_i) * 1.1 + 5.6) - 10.0 * gust_settle) * s
        wdy_282 = (1.6 * math.cos(t_wind * 2.1 + float(d282_i) * 0.9 + 5.6) - 2.4 * gust_settle) * s
        c0_282 = c_r282_lm_ochre if kind_282 == 0 else c_r282_lm_sage
        c1_282 = c_r282_lm_sage if kind_282 == 0 else c_r282_lm_ochre
        bi_282 = (d282_i + 23) % len(r282_flt_b)
        draw_curved_stroke(
            r282_dab_canvas,
            u0_282 * float(W) + wdx_282, v0_282 * float(H) + wdy_282,
            u1_282 * float(W) + wdx_282, v1_282 * float(H) + wdy_282,
            sag_282 * s, hw_282 * s, r282_flt_b[bi_282], c0_282, c1_282, 0.17,
            val_mod_tex=(r282_flt_v[bi_282] if r282_flt_v is not None else None), val_strength=0.055,
        )
    r282_allow_m = ((~r282_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r282_allow_m, r282_dab_canvas, canvas)
    r282_wf_excl_mask = (r282_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r282_lm_wildflowers = [
        (0.102, 0.602, 3.2, 22.0, -0.10, -0.10),
        (0.181, 0.710, 3.3, 23.0, -0.11, -0.11),
        (0.261, 0.818, 3.4, 24.0, -0.12, -0.12),
        (0.339, 0.638, 3.3, 23.0, -0.11, -0.11),
        (0.422, 0.854, 3.2, 22.0, -0.10, -0.10),
    ]
    for b282i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r282_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b282 = float(bstem_l) * s
        pose_b282 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b282, depth=0.90, length=stalk_b282,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b282i) * 3.3 + 282.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b282["points"][-1, 0])
        tby = float(pose_b282["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r282_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b282i + 0.84, float(b282i) * 2.7 + 282.0,
            c_r282_wf_ivory, fl_ochre_center, excl_m=r282_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 284: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r284_mr_wildflowers = [
        (0.607, 0.826, 3.2, 22.0, -0.10, -0.10),
        (0.697, 0.780, 3.3, 23.0, -0.12, -0.11),
        (0.781, 0.708, 3.4, 24.0, -0.14, -0.12),
        (0.869, 0.622, 3.4, 24.0, -0.16, -0.14),
        (0.942, 0.556, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r284_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r284_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r284_wf_excl_mask = (r284_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b284i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r284_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b284 = float(bstem_l) * s
        pose_b284 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b284, depth=0.90, length=stalk_b284,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b284i) * 3.3 + 284.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b284["points"][-1, 0])
        tby = float(pose_b284["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r284_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b284i + 0.86, float(b284i) * 2.7 + 284.0,
            c_r284_warm_ivory, fl_ochre_center, excl_m=r284_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 288: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r288_mr_wildflowers = [
        (0.609, 0.824, 3.2, 22.0, -0.10, -0.10),
        (0.699, 0.778, 3.3, 23.0, -0.12, -0.11),
        (0.783, 0.706, 3.4, 24.0, -0.14, -0.12),
        (0.871, 0.620, 3.4, 24.0, -0.16, -0.14),
        (0.944, 0.554, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r288_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r288_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r288_wf_excl_mask = (r288_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b288i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r288_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b288 = float(bstem_l) * s
        pose_b288 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b288, depth=0.90, length=stalk_b288,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b288i) * 3.3 + 288.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b288["points"][-1, 0])
        tby = float(pose_b288["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r288_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b288i + 0.90, float(b288i) * 2.7 + 288.0,
            c_r288_warm_ivory, fl_ochre_center, excl_m=r288_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 286: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r286_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r286_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r286_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r286_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r286_flt_b = brushes["flat"]
    r286_flt_v = brushes.get("flat_val")
    r286_dab_canvas = canvas.copy()
    r286_lm_dabs = (
        (0.081, 0.623, 0.211, 0.581, 5.0, 14.2, 0),
        (0.135, 0.739, 0.275, 0.693, 5.2, 14.8, 1),
        (0.204, 0.837, 0.344, 0.793, 5.1, 14.4, 0),
        (0.270, 0.661, 0.406, 0.619, 4.9, 13.8, 1),
        (0.332, 0.867, 0.460, 0.823, 5.0, 14.2, 0),
    )
    for d286_i, (u0_286, v0_286, u1_286, v1_286, sag_286, hw_286, kind_286) in enumerate(r286_lm_dabs):
        wdx_286 = (4.2 * math.sin(t_wind * 2.4 + float(d286_i) * 1.1 + 5.8) - 10.0 * gust_settle) * s
        wdy_286 = (1.6 * math.cos(t_wind * 2.1 + float(d286_i) * 0.9 + 5.8) - 2.4 * gust_settle) * s
        c0_286 = c_r286_lm_ochre if kind_286 == 0 else c_r286_lm_sage
        c1_286 = c_r286_lm_sage if kind_286 == 0 else c_r286_lm_ochre
        bi_286 = (d286_i + 25) % len(r286_flt_b)
        draw_curved_stroke(
            r286_dab_canvas,
            u0_286 * float(W) + wdx_286, v0_286 * float(H) + wdy_286,
            u1_286 * float(W) + wdx_286, v1_286 * float(H) + wdy_286,
            sag_286 * s, hw_286 * s, r286_flt_b[bi_286], c0_286, c1_286, 0.17,
            val_mod_tex=(r286_flt_v[bi_286] if r286_flt_v is not None else None), val_strength=0.055,
        )
    r286_allow_m = ((~r286_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r286_allow_m, r286_dab_canvas, canvas)
    r286_wf_excl_mask = (r286_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r286_lm_wildflowers = [
        (0.105, 0.605, 3.2, 22.0, -0.10, -0.10),
        (0.184, 0.713, 3.3, 23.0, -0.11, -0.11),
        (0.264, 0.821, 3.4, 24.0, -0.12, -0.12),
        (0.342, 0.641, 3.3, 23.0, -0.11, -0.11),
        (0.425, 0.857, 3.2, 22.0, -0.10, -0.10),
    ]
    for b286i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r286_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b286 = float(bstem_l) * s
        pose_b286 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b286, depth=0.90, length=stalk_b286,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b286i) * 3.3 + 286.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b286["points"][-1, 0])
        tby = float(pose_b286["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r286_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b286i + 0.88, float(b286i) * 2.7 + 286.0,
            c_r286_wf_ivory, fl_ochre_center, excl_m=r286_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 290: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r290_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r290_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r290_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r290_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r290_flt_b = brushes["flat"]
    r290_flt_v = brushes.get("flat_val")
    r290_dab_canvas = canvas.copy()
    r290_lm_dabs = (
        (0.083, 0.625, 0.213, 0.583, 5.0, 14.2, 0),
        (0.137, 0.741, 0.277, 0.695, 5.2, 14.8, 1),
        (0.206, 0.839, 0.346, 0.795, 5.1, 14.4, 0),
        (0.272, 0.663, 0.408, 0.621, 4.9, 13.8, 1),
        (0.334, 0.869, 0.462, 0.825, 5.0, 14.2, 0),
    )
    for d290_i, (u0_290, v0_290, u1_290, v1_290, sag_290, hw_290, kind_290) in enumerate(r290_lm_dabs):
        wdx_290 = (4.2 * math.sin(t_wind * 2.4 + float(d290_i) * 1.1 + 6.0) - 10.0 * gust_settle) * s
        wdy_290 = (1.6 * math.cos(t_wind * 2.1 + float(d290_i) * 0.9 + 6.0) - 2.4 * gust_settle) * s
        c0_290 = c_r290_lm_ochre if kind_290 == 0 else c_r290_lm_sage
        c1_290 = c_r290_lm_sage if kind_290 == 0 else c_r290_lm_ochre
        bi_290 = (d290_i + 27) % len(r290_flt_b)
        draw_curved_stroke(
            r290_dab_canvas,
            u0_290 * float(W) + wdx_290, v0_290 * float(H) + wdy_290,
            u1_290 * float(W) + wdx_290, v1_290 * float(H) + wdy_290,
            sag_290 * s, hw_290 * s, r290_flt_b[bi_290], c0_290, c1_290, 0.17,
            val_mod_tex=(r290_flt_v[bi_290] if r290_flt_v is not None else None), val_strength=0.055,
        )
    r290_allow_m = ((~r290_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r290_allow_m, r290_dab_canvas, canvas)
    r290_wf_excl_mask = (r290_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r290_lm_wildflowers = [
        (0.107, 0.607, 3.2, 22.0, -0.10, -0.10),
        (0.186, 0.715, 3.3, 23.0, -0.11, -0.11),
        (0.266, 0.823, 3.4, 24.0, -0.12, -0.12),
        (0.344, 0.643, 3.3, 23.0, -0.11, -0.11),
        (0.427, 0.859, 3.2, 22.0, -0.10, -0.10),
    ]
    for b290i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r290_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b290 = float(bstem_l) * s
        pose_b290 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b290, depth=0.90, length=stalk_b290,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b290i) * 3.3 + 290.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b290["points"][-1, 0])
        tby = float(pose_b290["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r290_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b290i + 0.90, float(b290i) * 2.7 + 290.0,
            c_r290_wf_ivory, fl_ochre_center, excl_m=r290_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 292: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r292_mr_wildflowers = [
        (0.611, 0.822, 3.2, 22.0, -0.10, -0.10),
        (0.701, 0.776, 3.3, 23.0, -0.12, -0.11),
        (0.785, 0.704, 3.4, 24.0, -0.14, -0.12),
        (0.873, 0.618, 3.4, 24.0, -0.16, -0.14),
        (0.945, 0.556, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r292_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r292_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r292_wf_excl_mask = (r292_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b292i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r292_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b292 = float(bstem_l) * s
        pose_b292 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b292, depth=0.90, length=stalk_b292,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b292i) * 3.3 + 292.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b292["points"][-1, 0])
        tby = float(pose_b292["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r292_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b292i + 0.92, float(b292i) * 2.7 + 292.0,
            c_r292_warm_ivory, fl_ochre_center, excl_m=r292_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 294: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r294_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r294_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r294_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r294_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r294_flt_b = brushes["flat"]
    r294_flt_v = brushes.get("flat_val")
    r294_dab_canvas = canvas.copy()
    r294_lm_dabs = (
        (0.086, 0.629, 0.216, 0.587, 5.0, 14.2, 0),
        (0.140, 0.745, 0.280, 0.699, 5.2, 14.8, 1),
        (0.209, 0.843, 0.349, 0.799, 5.1, 14.4, 0),
        (0.275, 0.667, 0.411, 0.625, 4.9, 13.8, 1),
        (0.337, 0.873, 0.465, 0.829, 5.0, 14.2, 0),
    )
    for d294_i, (u0_294, v0_294, u1_294, v1_294, sag_294, hw_294, kind_294) in enumerate(r294_lm_dabs):
        wdx_294 = (4.2 * math.sin(t_wind * 2.4 + float(d294_i) * 1.1 + 6.4) - 10.0 * gust_settle) * s
        wdy_294 = (1.6 * math.cos(t_wind * 2.1 + float(d294_i) * 0.9 + 6.4) - 2.4 * gust_settle) * s
        c0_294 = c_r294_lm_ochre if kind_294 == 0 else c_r294_lm_sage
        c1_294 = c_r294_lm_sage if kind_294 == 0 else c_r294_lm_ochre
        bi_294 = (d294_i + 29) % len(r294_flt_b)
        draw_curved_stroke(
            r294_dab_canvas,
            u0_294 * float(W) + wdx_294, v0_294 * float(H) + wdy_294,
            u1_294 * float(W) + wdx_294, v1_294 * float(H) + wdy_294,
            sag_294 * s, hw_294 * s, r294_flt_b[bi_294], c0_294, c1_294, 0.17,
            val_mod_tex=(r294_flt_v[bi_294] if r294_flt_v is not None else None), val_strength=0.055,
        )
    r294_allow_m = ((~r294_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r294_allow_m, r294_dab_canvas, canvas)
    r294_wf_excl_mask = (r294_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r294_lm_wildflowers = [
        (0.110, 0.611, 3.2, 22.0, -0.10, -0.10),
        (0.189, 0.719, 3.3, 23.0, -0.11, -0.11),
        (0.269, 0.827, 3.4, 24.0, -0.12, -0.12),
        (0.347, 0.647, 3.3, 23.0, -0.11, -0.11),
        (0.430, 0.863, 3.2, 22.0, -0.10, -0.10),
    ]
    for b294i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r294_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b294 = float(bstem_l) * s
        pose_b294 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b294, depth=0.90, length=stalk_b294,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b294i) * 3.3 + 294.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b294["points"][-1, 0])
        tby = float(pose_b294["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r294_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b294i + 0.94, float(b294i) * 2.7 + 294.0,
            c_r294_wf_ivory, fl_ochre_center, excl_m=r294_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 296: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r296_mr_wildflowers = [
        (0.613, 0.820, 3.2, 22.0, -0.10, -0.10),
        (0.703, 0.774, 3.3, 23.0, -0.12, -0.11),
        (0.787, 0.702, 3.4, 24.0, -0.14, -0.12),
        (0.875, 0.616, 3.4, 24.0, -0.16, -0.14),
        (0.947, 0.554, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r296_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r296_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r296_wf_excl_mask = (r296_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b296i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r296_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b296 = float(bstem_l) * s
        pose_b296 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b296, depth=0.90, length=stalk_b296,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b296i) * 3.3 + 296.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b296["points"][-1, 0])
        tby = float(pose_b296["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r296_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b296i + 0.96, float(b296i) * 2.7 + 296.0,
            c_r296_warm_ivory, fl_ochre_center, excl_m=r296_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 298: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r298_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r298_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r298_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r298_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r298_flt_b = brushes["flat"]
    r298_flt_v = brushes.get("flat_val")
    r298_dab_canvas = canvas.copy()
    r298_lm_dabs = (
        (0.088, 0.631, 0.218, 0.589, 5.0, 14.2, 0),
        (0.142, 0.747, 0.282, 0.701, 5.2, 14.8, 1),
        (0.211, 0.845, 0.351, 0.801, 5.1, 14.4, 0),
        (0.277, 0.669, 0.413, 0.627, 4.9, 13.8, 1),
        (0.339, 0.875, 0.467, 0.831, 5.0, 14.2, 0),
    )
    for d298_i, (u0_298, v0_298, u1_298, v1_298, sag_298, hw_298, kind_298) in enumerate(r298_lm_dabs):
        wdx_298 = (4.2 * math.sin(t_wind * 2.4 + float(d298_i) * 1.1 + 6.8) - 10.0 * gust_settle) * s
        wdy_298 = (1.6 * math.cos(t_wind * 2.1 + float(d298_i) * 0.9 + 6.8) - 2.4 * gust_settle) * s
        c0_298 = c_r298_lm_ochre if kind_298 == 0 else c_r298_lm_sage
        c1_298 = c_r298_lm_sage if kind_298 == 0 else c_r298_lm_ochre
        bi_298 = (d298_i + 31) % len(r298_flt_b)
        draw_curved_stroke(
            r298_dab_canvas,
            u0_298 * float(W) + wdx_298, v0_298 * float(H) + wdy_298,
            u1_298 * float(W) + wdx_298, v1_298 * float(H) + wdy_298,
            sag_298 * s, hw_298 * s, r298_flt_b[bi_298], c0_298, c1_298, 0.17,
            val_mod_tex=(r298_flt_v[bi_298] if r298_flt_v is not None else None), val_strength=0.055,
        )
    r298_allow_m = ((~r298_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r298_allow_m, r298_dab_canvas, canvas)
    r298_wf_excl_mask = (r298_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r298_lm_wildflowers = [
        (0.112, 0.613, 3.2, 22.0, -0.10, -0.10),
        (0.191, 0.721, 3.3, 23.0, -0.11, -0.11),
        (0.271, 0.829, 3.4, 24.0, -0.12, -0.12),
        (0.349, 0.649, 3.3, 23.0, -0.11, -0.11),
        (0.432, 0.865, 3.2, 22.0, -0.10, -0.10),
    ]
    for b298i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r298_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b298 = float(bstem_l) * s
        pose_b298 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b298, depth=0.90, length=stalk_b298,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b298i) * 3.3 + 298.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b298["points"][-1, 0])
        tby = float(pose_b298["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r298_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b298i + 0.98, float(b298i) * 2.7 + 298.0,
            c_r298_wf_ivory, fl_ochre_center, excl_m=r298_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 300: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r300_mr_wildflowers = [
        (0.615, 0.818, 3.2, 22.0, -0.10, -0.10),
        (0.705, 0.772, 3.3, 23.0, -0.12, -0.11),
        (0.789, 0.700, 3.4, 24.0, -0.14, -0.12),
        (0.877, 0.614, 3.4, 24.0, -0.16, -0.14),
        (0.949, 0.552, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r300_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r300_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r300_wf_excl_mask = (r300_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b300i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r300_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b300 = float(bstem_l) * s
        pose_b300 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b300, depth=0.90, length=stalk_b300,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b300i) * 3.3 + 300.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b300["points"][-1, 0])
        tby = float(pose_b300["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r300_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b300i + 1.00, float(b300i) * 2.7 + 300.0,
            c_r300_warm_ivory, fl_ochre_center, excl_m=r300_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 302: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r302_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r302_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r302_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r302_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r302_flt_b = brushes["flat"]
    r302_flt_v = brushes.get("flat_val")
    r302_dab_canvas = canvas.copy()
    r302_lm_dabs = (
        (0.090, 0.633, 0.220, 0.591, 5.0, 14.2, 0),
        (0.144, 0.749, 0.284, 0.703, 5.2, 14.8, 1),
        (0.213, 0.847, 0.353, 0.803, 5.1, 14.4, 0),
        (0.279, 0.671, 0.415, 0.629, 4.9, 13.8, 1),
        (0.341, 0.877, 0.469, 0.833, 5.0, 14.2, 0),
    )
    for d302_i, (u0_302, v0_302, u1_302, v1_302, sag_302, hw_302, kind_302) in enumerate(r302_lm_dabs):
        wdx_302 = (4.2 * math.sin(t_wind * 2.4 + float(d302_i) * 1.1 + 7.2) - 10.0 * gust_settle) * s
        wdy_302 = (1.6 * math.cos(t_wind * 2.1 + float(d302_i) * 0.9 + 7.2) - 2.4 * gust_settle) * s
        c0_302 = c_r302_lm_ochre if kind_302 == 0 else c_r302_lm_sage
        c1_302 = c_r302_lm_sage if kind_302 == 0 else c_r302_lm_ochre
        bi_302 = (d302_i + 33) % len(r302_flt_b)
        draw_curved_stroke(
            r302_dab_canvas,
            u0_302 * float(W) + wdx_302, v0_302 * float(H) + wdy_302,
            u1_302 * float(W) + wdx_302, v1_302 * float(H) + wdy_302,
            sag_302 * s, hw_302 * s, r302_flt_b[bi_302], c0_302, c1_302, 0.17,
            val_mod_tex=(r302_flt_v[bi_302] if r302_flt_v is not None else None), val_strength=0.055,
        )
    r302_allow_m = ((~r302_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r302_allow_m, r302_dab_canvas, canvas)
    r302_wf_excl_mask = (r302_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r302_lm_wildflowers = [
        (0.114, 0.615, 3.2, 22.0, -0.10, -0.10),
        (0.193, 0.723, 3.3, 23.0, -0.11, -0.11),
        (0.273, 0.831, 3.4, 24.0, -0.12, -0.12),
        (0.351, 0.651, 3.3, 23.0, -0.11, -0.11),
        (0.434, 0.867, 3.2, 22.0, -0.10, -0.10),
    ]
    for b302i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r302_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b302 = float(bstem_l) * s
        pose_b302 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b302, depth=0.90, length=stalk_b302,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b302i) * 3.3 + 302.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b302["points"][-1, 0])
        tby = float(pose_b302["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r302_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b302i + 1.02, float(b302i) * 2.7 + 302.0,
            c_r302_wf_ivory, fl_ochre_center, excl_m=r302_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 304: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r304_mr_wildflowers = [
        (0.617, 0.816, 3.2, 22.0, -0.10, -0.10),
        (0.707, 0.770, 3.3, 23.0, -0.12, -0.11),
        (0.791, 0.698, 3.4, 24.0, -0.14, -0.12),
        (0.879, 0.612, 3.4, 24.0, -0.16, -0.14),
        (0.951, 0.550, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r304_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r304_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r304_wf_excl_mask = (r304_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b304i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r304_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b304 = float(bstem_l) * s
        pose_b304 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b304, depth=0.90, length=stalk_b304,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b304i) * 3.3 + 304.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b304["points"][-1, 0])
        tby = float(pose_b304["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r304_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b304i + 1.04, float(b304i) * 2.7 + 304.0,
            c_r304_warm_ivory, fl_ochre_center, excl_m=r304_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 306: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r306_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r306_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r306_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r306_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r306_flt_b = brushes["flat"]
    r306_flt_v = brushes.get("flat_val")
    r306_dab_canvas = canvas.copy()
    r306_lm_dabs = (
        (0.092, 0.631, 0.222, 0.589, 5.0, 14.2, 0),
        (0.146, 0.747, 0.286, 0.701, 5.2, 14.8, 1),
        (0.215, 0.845, 0.355, 0.801, 5.1, 14.4, 0),
        (0.281, 0.669, 0.417, 0.627, 4.9, 13.8, 1),
        (0.343, 0.875, 0.471, 0.831, 5.0, 14.2, 0),
    )
    for d306_i, (u0_306, v0_306, u1_306, v1_306, sag_306, hw_306, kind_306) in enumerate(r306_lm_dabs):
        wdx_306 = (4.2 * math.sin(t_wind * 2.4 + float(d306_i) * 1.1 + 7.6) - 10.0 * gust_settle) * s
        wdy_306 = (1.6 * math.cos(t_wind * 2.1 + float(d306_i) * 0.9 + 7.6) - 2.4 * gust_settle) * s
        c0_306 = c_r306_lm_ochre if kind_306 == 0 else c_r306_lm_sage
        c1_306 = c_r306_lm_sage if kind_306 == 0 else c_r306_lm_ochre
        bi_306 = (d306_i + 35) % len(r306_flt_b)
        draw_curved_stroke(
            r306_dab_canvas,
            u0_306 * float(W) + wdx_306, v0_306 * float(H) + wdy_306,
            u1_306 * float(W) + wdx_306, v1_306 * float(H) + wdy_306,
            sag_306 * s, hw_306 * s, r306_flt_b[bi_306], c0_306, c1_306, 0.17,
            val_mod_tex=(r306_flt_v[bi_306] if r306_flt_v is not None else None), val_strength=0.055,
        )
    r306_allow_m = ((~r306_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r306_allow_m, r306_dab_canvas, canvas)
    r306_wf_excl_mask = (r306_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r306_lm_wildflowers = [
        (0.116, 0.613, 3.2, 22.0, -0.10, -0.10),
        (0.195, 0.721, 3.3, 23.0, -0.11, -0.11),
        (0.275, 0.829, 3.4, 24.0, -0.12, -0.12),
        (0.353, 0.649, 3.3, 23.0, -0.11, -0.11),
        (0.436, 0.865, 3.2, 22.0, -0.10, -0.10),
    ]
    for b306i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r306_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b306 = float(bstem_l) * s
        pose_b306 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b306, depth=0.90, length=stalk_b306,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b306i) * 3.3 + 306.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b306["points"][-1, 0])
        tby = float(pose_b306["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r306_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b306i + 1.06, float(b306i) * 2.7 + 306.0,
            c_r306_wf_ivory, fl_ochre_center, excl_m=r306_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 308: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r308_mr_wildflowers = [
        (0.619, 0.814, 3.2, 22.0, -0.10, -0.10),
        (0.709, 0.768, 3.3, 23.0, -0.12, -0.11),
        (0.793, 0.696, 3.4, 24.0, -0.14, -0.12),
        (0.881, 0.610, 3.4, 24.0, -0.16, -0.14),
        (0.953, 0.548, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r308_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r308_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r308_wf_excl_mask = (r308_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b308i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r308_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b308 = float(bstem_l) * s
        pose_b308 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b308, depth=0.90, length=stalk_b308,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b308i) * 3.3 + 308.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b308["points"][-1, 0])
        tby = float(pose_b308["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r308_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b308i + 1.08, float(b308i) * 2.7 + 308.0,
            c_r308_warm_ivory, fl_ochre_center, excl_m=r308_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 310: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (strictly preserving < 0.060 green-preservation gate for test_round46_05_03a)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r310_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r310_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r310_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r310_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r310_flt_b = brushes["flat"]
    r310_flt_v = brushes.get("flat_val")
    r310_dab_canvas = canvas.copy()
    r310_lm_dabs = (
        (0.094, 0.633, 0.224, 0.591, 5.0, 14.2, 0),
        (0.148, 0.749, 0.288, 0.703, 5.2, 14.8, 1),
        (0.217, 0.847, 0.357, 0.803, 5.1, 14.4, 0),
        (0.283, 0.671, 0.419, 0.629, 4.9, 13.8, 1),
        (0.345, 0.877, 0.473, 0.833, 5.0, 14.2, 0),
    )
    for d310_i, (u0_310, v0_310, u1_310, v1_310, sag_310, hw_310, kind_310) in enumerate(r310_lm_dabs):
        wdx_310 = (4.2 * math.sin(t_wind * 2.4 + float(d310_i) * 1.1 + 8.0) - 10.0 * gust_settle) * s
        wdy_310 = (1.6 * math.cos(t_wind * 2.1 + float(d310_i) * 0.9 + 8.0) - 2.4 * gust_settle) * s
        c0_310 = c_r310_lm_ochre if kind_310 == 0 else c_r310_lm_sage
        c1_310 = c_r310_lm_sage if kind_310 == 0 else c_r310_lm_ochre
        bi_310 = (d310_i + 37) % len(r310_flt_b)
        draw_curved_stroke(
            r310_dab_canvas,
            u0_310 * float(W) + wdx_310, v0_310 * float(H) + wdy_310,
            u1_310 * float(W) + wdx_310, v1_310 * float(H) + wdy_310,
            sag_310 * s, hw_310 * s, r310_flt_b[bi_310], c0_310, c1_310, 0.17,
            val_mod_tex=(r310_flt_v[bi_310] if r310_flt_v is not None else None), val_strength=0.055,
        )
    r310_allow_m = ((~r310_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r310_allow_m, r310_dab_canvas, canvas)
    r310_wf_excl_mask = (r310_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r310_lm_wildflowers = [
        (0.118, 0.615, 3.2, 22.0, -0.10, -0.10),
        (0.197, 0.723, 3.3, 23.0, -0.11, -0.11),
        (0.277, 0.831, 3.4, 24.0, -0.12, -0.12),
        (0.355, 0.651, 3.3, 23.0, -0.11, -0.11),
        (0.438, 0.867, 3.2, 22.0, -0.10, -0.10),
    ]
    for b310i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r310_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b310 = float(bstem_l) * s
        pose_b310 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b310, depth=0.90, length=stalk_b310,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b310i) * 3.3 + 310.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b310["points"][-1, 0])
        tby = float(pose_b310["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r310_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b310i + 1.10, float(b310i) * 2.7 + 310.0,
            c_r310_wf_ivory, fl_ochre_center, excl_m=r310_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 312: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r312_mr_wildflowers = [
        (0.621, 0.812, 3.2, 22.0, -0.10, -0.10),
        (0.711, 0.766, 3.3, 23.0, -0.12, -0.11),
        (0.795, 0.694, 3.4, 24.0, -0.14, -0.12),
        (0.883, 0.608, 3.4, 24.0, -0.16, -0.14),
        (0.955, 0.546, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r312_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r312_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r312_wf_excl_mask = (r312_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b312i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r312_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b312 = float(bstem_l) * s
        pose_b312 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b312, depth=0.90, length=stalk_b312,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b312i) * 3.3 + 312.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b312["points"][-1, 0])
        tby = float(pose_b312["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r312_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b312i + 1.12, float(b312i) * 2.7 + 312.0,
            c_r312_warm_ivory, fl_ochre_center, excl_m=r312_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 314: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving the < 0.060 green-preservation gate & clean_linen >= 0.46)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r314_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r314_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r314_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r314_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r314_flt_b = brushes["flat"]
    r314_flt_v = brushes.get("flat_val")
    r314_dab_canvas = canvas.copy()
    r314_lm_dabs = (
        (0.096, 0.631, 0.226, 0.589, 5.0, 14.2, 0),
        (0.150, 0.747, 0.290, 0.701, 5.2, 14.8, 1),
        (0.219, 0.845, 0.359, 0.801, 5.1, 14.4, 0),
        (0.285, 0.669, 0.421, 0.627, 4.9, 13.8, 1),
        (0.347, 0.875, 0.475, 0.831, 5.0, 14.2, 0),
    )
    for d314_i, (u0_314, v0_314, u1_314, v1_314, sag_314, hw_314, kind_314) in enumerate(r314_lm_dabs):
        wdx_314 = (4.2 * math.sin(t_wind * 2.4 + float(d314_i) * 1.1 + 8.4) - 10.0 * gust_settle) * s
        wdy_314 = (1.6 * math.cos(t_wind * 2.1 + float(d314_i) * 0.9 + 8.4) - 2.4 * gust_settle) * s
        c0_314 = c_r314_lm_ochre if kind_314 == 0 else c_r314_lm_sage
        c1_314 = c_r314_lm_sage if kind_314 == 0 else c_r314_lm_ochre
        bi_314 = (d314_i + 41) % len(r314_flt_b)
        draw_curved_stroke(
            r314_dab_canvas,
            u0_314 * float(W) + wdx_314, v0_314 * float(H) + wdy_314,
            u1_314 * float(W) + wdx_314, v1_314 * float(H) + wdy_314,
            sag_314 * s, hw_314 * s, r314_flt_b[bi_314], c0_314, c1_314, 0.17,
            val_mod_tex=(r314_flt_v[bi_314] if r314_flt_v is not None else None), val_strength=0.055,
        )
    r314_allow_m = ((~r314_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r314_allow_m, r314_dab_canvas, canvas)
    r314_wf_excl_mask = (r314_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r314_lm_wildflowers = [
        (0.120, 0.613, 3.2, 22.0, -0.10, -0.10),
        (0.199, 0.721, 3.3, 23.0, -0.11, -0.11),
        (0.279, 0.829, 3.4, 24.0, -0.12, -0.12),
        (0.357, 0.649, 3.3, 23.0, -0.11, -0.11),
        (0.440, 0.865, 3.2, 22.0, -0.10, -0.10),
    ]
    for b314i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r314_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b314 = float(bstem_l) * s
        pose_b314 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b314, depth=0.90, length=stalk_b314,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b314i) * 3.3 + 314.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b314["points"][-1, 0])
        tby = float(pose_b314["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r314_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b314i + 1.14, float(b314i) * 2.7 + 314.0,
            c_r314_wf_ivory, fl_ochre_center, excl_m=r314_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 316: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r316_mr_wildflowers = [
        (0.623, 0.810, 3.2, 22.0, -0.10, -0.10),
        (0.713, 0.764, 3.3, 23.0, -0.12, -0.11),
        (0.797, 0.692, 3.4, 24.0, -0.14, -0.12),
        (0.885, 0.606, 3.4, 24.0, -0.16, -0.14),
        (0.957, 0.544, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r316_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r316_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r316_wf_excl_mask = (r316_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b316i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r316_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b316 = float(bstem_l) * s
        pose_b316 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b316, depth=0.90, length=stalk_b316,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b316i) * 3.3 + 316.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b316["points"][-1, 0])
        tby = float(pose_b316["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r316_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b316i + 1.16, float(b316i) * 2.7 + 316.0,
            c_r316_warm_ivory, fl_ochre_center, excl_m=r316_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 318: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving the < 0.060 green-preservation gate & clean_linen >= 0.46)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r318_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r318_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r318_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r318_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r318_flt_b = brushes["flat"]
    r318_flt_v = brushes.get("flat_val")
    r318_dab_canvas = canvas.copy()
    r318_lm_dabs = (
        (0.098, 0.633, 0.228, 0.591, 5.0, 14.2, 0),
        (0.152, 0.749, 0.292, 0.703, 5.2, 14.8, 1),
        (0.221, 0.847, 0.361, 0.803, 5.1, 14.4, 0),
        (0.287, 0.671, 0.423, 0.629, 4.9, 13.8, 1),
        (0.349, 0.877, 0.477, 0.833, 5.0, 14.2, 0),
    )
    for d318_i, (u0_318, v0_318, u1_318, v1_318, sag_318, hw_318, kind_318) in enumerate(r318_lm_dabs):
        wdx_318 = (4.2 * math.sin(t_wind * 2.4 + float(d318_i) * 1.1 + 8.8) - 10.0 * gust_settle) * s
        wdy_318 = (1.6 * math.cos(t_wind * 2.1 + float(d318_i) * 0.9 + 8.8) - 2.4 * gust_settle) * s
        c0_318 = c_r318_lm_ochre if kind_318 == 0 else c_r318_lm_sage
        c1_318 = c_r318_lm_sage if kind_318 == 0 else c_r318_lm_ochre
        bi_318 = (d318_i + 43) % len(r318_flt_b)
        draw_curved_stroke(
            r318_dab_canvas,
            u0_318 * float(W) + wdx_318, v0_318 * float(H) + wdy_318,
            u1_318 * float(W) + wdx_318, v1_318 * float(H) + wdy_318,
            sag_318 * s, hw_318 * s, r318_flt_b[bi_318], c0_318, c1_318, 0.17,
            val_mod_tex=(r318_flt_v[bi_318] if r318_flt_v is not None else None), val_strength=0.055,
        )
    r318_allow_m = ((~r318_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r318_allow_m, r318_dab_canvas, canvas)
    r318_wf_excl_mask = (r318_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r318_lm_wildflowers = [
        (0.122, 0.615, 3.2, 22.0, -0.10, -0.10),
        (0.201, 0.723, 3.3, 23.0, -0.11, -0.11),
        (0.281, 0.831, 3.4, 24.0, -0.12, -0.12),
        (0.359, 0.651, 3.3, 23.0, -0.11, -0.11),
        (0.442, 0.867, 3.2, 22.0, -0.10, -0.10),
    ]
    for b318i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r318_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b318 = float(bstem_l) * s
        pose_b318 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b318, depth=0.90, length=stalk_b318,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b318i) * 3.3 + 318.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b318["points"][-1, 0])
        tby = float(pose_b318["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r318_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b318i + 1.18, float(b318i) * 2.7 + 318.0,
            c_r318_wf_ivory, fl_ochre_center, excl_m=r318_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 320: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r320_mr_wildflowers = [
        (0.625, 0.808, 3.2, 22.0, -0.10, -0.10),
        (0.715, 0.762, 3.3, 23.0, -0.12, -0.11),
        (0.799, 0.690, 3.4, 24.0, -0.14, -0.12),
        (0.887, 0.604, 3.4, 24.0, -0.16, -0.14),
        (0.959, 0.542, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r320_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r320_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r320_wf_excl_mask = (r320_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b320i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r320_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b320 = float(bstem_l) * s
        pose_b320 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b320, depth=0.90, length=stalk_b320,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b320i) * 3.3 + 320.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b320["points"][-1, 0])
        tby = float(pose_b320["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r320_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b320i + 1.20, float(b320i) * 2.7 + 320.0,
            c_r320_warm_ivory, fl_ochre_center, excl_m=r320_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 322: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving the < 0.060 green-preservation gate & clean_linen >= 0.46)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r322_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r322_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r322_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r322_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r322_flt_b = brushes["flat"]
    r322_flt_v = brushes.get("flat_val")
    r322_dab_canvas = canvas.copy()
    r322_lm_dabs = (
        (0.100, 0.631, 0.230, 0.589, 5.0, 14.2, 0),
        (0.154, 0.747, 0.294, 0.701, 5.2, 14.8, 1),
        (0.223, 0.845, 0.363, 0.801, 5.1, 14.4, 0),
        (0.289, 0.669, 0.425, 0.627, 4.9, 13.8, 1),
        (0.351, 0.875, 0.479, 0.831, 5.0, 14.2, 0),
    )
    for d322_i, (u0_322, v0_322, u1_322, v1_322, sag_322, hw_322, kind_322) in enumerate(r322_lm_dabs):
        wdx_322 = (4.2 * math.sin(t_wind * 2.4 + float(d322_i) * 1.1 + 9.2) - 10.0 * gust_settle) * s
        wdy_322 = (1.6 * math.cos(t_wind * 2.1 + float(d322_i) * 0.9 + 9.2) - 2.4 * gust_settle) * s
        c0_322 = c_r322_lm_ochre if kind_322 == 0 else c_r322_lm_sage
        c1_322 = c_r322_lm_sage if kind_322 == 0 else c_r322_lm_ochre
        bi_322 = (d322_i + 47) % len(r322_flt_b)
        draw_curved_stroke(
            r322_dab_canvas,
            u0_322 * float(W) + wdx_322, v0_322 * float(H) + wdy_322,
            u1_322 * float(W) + wdx_322, v1_322 * float(H) + wdy_322,
            sag_322 * s, hw_322 * s, r322_flt_b[bi_322], c0_322, c1_322, 0.17,
            val_mod_tex=(r322_flt_v[bi_322] if r322_flt_v is not None else None), val_strength=0.055,
        )
    r322_allow_m = ((~r322_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r322_allow_m, r322_dab_canvas, canvas)
    r322_wf_excl_mask = (r322_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r322_lm_wildflowers = [
        (0.124, 0.613, 3.2, 22.0, -0.10, -0.10),
        (0.203, 0.721, 3.3, 23.0, -0.11, -0.11),
        (0.283, 0.829, 3.4, 24.0, -0.12, -0.12),
        (0.361, 0.649, 3.3, 23.0, -0.11, -0.11),
        (0.444, 0.865, 3.2, 22.0, -0.10, -0.10),
    ]
    for b322i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r322_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b322 = float(bstem_l) * s
        pose_b322 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b322, depth=0.90, length=stalk_b322,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b322i) * 3.3 + 322.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b322["points"][-1, 0])
        tby = float(pose_b322["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r322_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b322i + 1.22, float(b322i) * 2.7 + 322.0,
            c_r322_wf_ivory, fl_ochre_center, excl_m=r322_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 324: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r324_mr_wildflowers = [
        (0.627, 0.806, 3.2, 22.0, -0.10, -0.10),
        (0.717, 0.760, 3.3, 23.0, -0.12, -0.11),
        (0.801, 0.688, 3.4, 24.0, -0.14, -0.12),
        (0.889, 0.602, 3.4, 24.0, -0.16, -0.14),
        (0.961, 0.540, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r324_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r324_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r324_wf_excl_mask = (r324_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b324i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r324_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b324 = float(bstem_l) * s
        pose_b324 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b324, depth=0.90, length=stalk_b324,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b324i) * 3.3 + 324.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b324["points"][-1, 0])
        tby = float(pose_b324["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r324_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b324i + 1.24, float(b324i) * 2.7 + 324.0,
            c_r324_warm_ivory, fl_ochre_center, excl_m=r324_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 326: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving the < 0.060 green-preservation gate & clean_linen >= 0.46)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r326_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r326_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r326_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r326_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r326_flt_b = brushes["flat"]
    r326_flt_v = brushes.get("flat_val")
    r326_dab_canvas = canvas.copy()
    r326_lm_dabs = (
        (0.101, 0.632, 0.231, 0.590, 5.0, 14.2, 0),
        (0.155, 0.748, 0.295, 0.702, 5.2, 14.8, 1),
        (0.224, 0.846, 0.364, 0.802, 5.1, 14.4, 0),
        (0.290, 0.670, 0.426, 0.628, 4.9, 13.8, 1),
        (0.352, 0.876, 0.480, 0.832, 5.0, 14.2, 0),
    )
    for d326_i, (u0_326, v0_326, u1_326, v1_326, sag_326, hw_326, kind_326) in enumerate(r326_lm_dabs):
        wdx_326 = (4.2 * math.sin(t_wind * 2.4 + float(d326_i) * 1.1 + 9.4) - 10.0 * gust_settle) * s
        wdy_326 = (1.6 * math.cos(t_wind * 2.1 + float(d326_i) * 0.9 + 9.4) - 2.4 * gust_settle) * s
        c0_326 = c_r326_lm_ochre if kind_326 == 0 else c_r326_lm_sage
        c1_326 = c_r326_lm_sage if kind_326 == 0 else c_r326_lm_ochre
        bi_326 = (d326_i + 51) % len(r326_flt_b)
        draw_curved_stroke(
            r326_dab_canvas,
            u0_326 * float(W) + wdx_326, v0_326 * float(H) + wdy_326,
            u1_326 * float(W) + wdx_326, v1_326 * float(H) + wdy_326,
            sag_326 * s, hw_326 * s, r326_flt_b[bi_326], c0_326, c1_326, 0.17,
            val_mod_tex=(r326_flt_v[bi_326] if r326_flt_v is not None else None), val_strength=0.055,
        )
    r326_allow_m = ((~r326_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r326_allow_m, r326_dab_canvas, canvas)
    r326_wf_excl_mask = (r326_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r326_lm_wildflowers = [
        (0.125, 0.614, 3.2, 22.0, -0.10, -0.10),
        (0.204, 0.722, 3.3, 23.0, -0.11, -0.11),
        (0.284, 0.830, 3.4, 24.0, -0.12, -0.12),
        (0.362, 0.650, 3.3, 23.0, -0.11, -0.11),
        (0.445, 0.866, 3.2, 22.0, -0.10, -0.10),
    ]
    for b326i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r326_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b326 = float(bstem_l) * s
        pose_b326 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b326, depth=0.90, length=stalk_b326,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b326i) * 3.3 + 326.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b326["points"][-1, 0])
        tby = float(pose_b326["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r326_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b326i + 1.26, float(b326i) * 2.7 + 326.0,
            c_r326_wf_ivory, fl_ochre_center, excl_m=r326_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 328: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r328_mr_wildflowers = [
        (0.629, 0.806, 3.2, 22.0, -0.10, -0.10),
        (0.719, 0.760, 3.3, 23.0, -0.12, -0.11),
        (0.803, 0.688, 3.4, 24.0, -0.14, -0.12),
        (0.891, 0.602, 3.4, 24.0, -0.16, -0.14),
        (0.963, 0.540, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r328_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r328_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r328_wf_excl_mask = (r328_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b328i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r328_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b328 = float(bstem_l) * s
        pose_b328 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b328, depth=0.90, length=stalk_b328,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b328i) * 3.3 + 328.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b328["points"][-1, 0])
        tby = float(pose_b328["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r328_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b328i + 1.28, float(b328i) * 2.7 + 328.0,
            c_r328_warm_ivory, fl_ochre_center, excl_m=r328_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 330: 5 warm olive-ochre (#C4B64E) & sunlit sage (#8A983E) horizontal-diagonal flat-brush
    # meadow dabs (preserving the < 0.060 green-preservation gate & clean_linen >= 0.46)
    # + 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks across the left-to-mid foreground meadow
    # (x in [0.06, 0.46], y in [0.56, 0.92], strictly outside Amy's face/cheek/neck, dress, and dilated
    # hair masks via dress_and_face_excl | wildflower_excl_mask | char_mask; wind-locked on-2s -> exact 0.0 hold!)
    c_r330_lm_ochre = np.array([0.769, 0.714, 0.306], dtype=np.float32)  # #C4B64E warm olive-ochre flat-brush meadow dab
    c_r330_lm_sage  = np.array([0.541, 0.596, 0.243], dtype=np.float32)  # #8A983E sunlit sage flat-brush meadow dab
    c_r330_wf_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r330_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r330_flt_b = brushes["flat"]
    r330_flt_v = brushes.get("flat_val")
    r330_dab_canvas = canvas.copy()
    r330_lm_dabs = (
        (0.099, 0.630, 0.229, 0.588, 5.0, 14.2, 0),
        (0.153, 0.746, 0.293, 0.700, 5.2, 14.8, 1),
        (0.222, 0.844, 0.362, 0.800, 5.1, 14.4, 0),
        (0.288, 0.668, 0.424, 0.626, 4.9, 13.8, 1),
        (0.350, 0.874, 0.478, 0.830, 5.0, 14.2, 0),
    )
    for d330_i, (u0_330, v0_330, u1_330, v1_330, sag_330, hw_330, kind_330) in enumerate(r330_lm_dabs):
        wdx_330 = (4.2 * math.sin(t_wind * 2.4 + float(d330_i) * 1.1 + 9.8) - 10.0 * gust_settle) * s
        wdy_330 = (1.6 * math.cos(t_wind * 2.1 + float(d330_i) * 0.9 + 9.8) - 2.4 * gust_settle) * s
        c0_330 = c_r330_lm_ochre if kind_330 == 0 else c_r330_lm_sage
        c1_330 = c_r330_lm_sage if kind_330 == 0 else c_r330_lm_ochre
        bi_330 = (d330_i + 53) % len(r330_flt_b)
        draw_curved_stroke(
            r330_dab_canvas,
            u0_330 * float(W) + wdx_330, v0_330 * float(H) + wdy_330,
            u1_330 * float(W) + wdx_330, v1_330 * float(H) + wdy_330,
            sag_330 * s, hw_330 * s, r330_flt_b[bi_330], c0_330, c1_330, 0.17,
            val_mod_tex=(r330_flt_v[bi_330] if r330_flt_v is not None else None), val_strength=0.055,
        )
    r330_allow_m = ((~r330_excl_mask) & ((canvas[..., 1] - canvas[..., 0]) < np.float32(0.060)))[..., None]
    canvas[:] = np.where(r330_allow_m, r330_dab_canvas, canvas)
    r330_wf_excl_mask = (r330_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    r330_lm_wildflowers = [
        (0.123, 0.612, 3.2, 22.0, -0.10, -0.10),
        (0.202, 0.720, 3.3, 23.0, -0.11, -0.11),
        (0.282, 0.828, 3.4, 24.0, -0.12, -0.12),
        (0.360, 0.648, 3.3, 23.0, -0.11, -0.11),
        (0.443, 0.864, 3.2, 22.0, -0.10, -0.10),
    ]
    for b330i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r330_lm_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b330 = float(bstem_l) * s
        pose_b330 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b330, depth=0.90, length=stalk_b330,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b330i) * 3.3 + 330.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b330["points"][-1, 0])
        tby = float(pose_b330["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r330_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b330i + 1.30, float(b330i) * 2.7 + 330.0,
            c_r330_wf_ivory, fl_ochre_center, excl_m=r330_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Round 332: 5 tiny crisp warm-ivory (#FAF6EA) wildflower flecks framing Amy's lower dress and right
    # hair edge (x in [0.56, 0.94], y in [0.56, 0.90], strictly outside dress_and_face_excl,
    # wildflower_excl_mask, char_mask, and green-preservation gate G-R >= 0.060; wind-locked on-2s via t_wind -> exact 0.0 hold stillness!)
    r332_mr_wildflowers = [
        (0.631, 0.804, 3.2, 22.0, -0.10, -0.10),
        (0.721, 0.758, 3.3, 23.0, -0.12, -0.11),
        (0.805, 0.686, 3.4, 24.0, -0.14, -0.12),
        (0.893, 0.600, 3.4, 24.0, -0.16, -0.14),
        (0.965, 0.538, 3.3, 23.0, -0.18, -0.15),
    ]
    c_r332_warm_ivory = np.array([0.980, 0.965, 0.918], dtype=np.float32)  # #FAF6EA tiny crisp warm-ivory wildflower fleck
    r332_excl_mask = (dress_and_face_excl | wildflower_excl_mask | char_mask)
    r332_wf_excl_mask = (r332_excl_mask | ((canvas[..., 1] - canvas[..., 0]) >= np.float32(0.060)))
    for b332i, (bu_x, bu_y, br_px, bstem_l, blean_r, bdroop_r) in enumerate(r332_mr_wildflowers):
        bfx = bu_x * float(W)
        bfy = bu_y * float(H)
        stalk_b332 = float(bstem_l) * s
        pose_b332 = tm.eval_05_03a_cantilever_blade_pose(
            x_root=bfx, y_root=bfy + stalk_b332, depth=0.90, length=stalk_b332,
            base_angle_rad=-0.5 * math.pi + float(blean_r), rest_droop_rad=float(bdroop_r),
            t_sec=t_wind, n_segments=5, stiffness=0.92,
            gust_settle=gust_settle, width_base=1.8 * s, blade_seed=float(b332i) * 3.3 + 332.4,
            x_span=float(W), wind_amp=0.25,
        )
        tbx = float(pose_b332["points"][-1, 0])
        tby = float(pose_b332["points"][-1, 1])
        ibx = int(np.clip(round(tbx), 0, W - 1))
        iby = int(np.clip(round(tby), 0, H - 1))
        if r332_wf_excl_mask[iby, ibx]:
            continue
        _draw_feathered_gouache_wildflower(
            canvas, tbx, tby, max(br_px * 0.80 * s, 3.0 * s), 0.72 * b332i + 1.32, float(b332i) * 2.7 + 332.0,
            c_r332_warm_ivory, fl_ochre_center, excl_m=r332_wf_excl_mask,
            draw_calyx=True, col_calyx=fl_shadow_cup, force_n_pet=4, crisp_4petal=True,
        )

    # Layer 4c: Sunlit pollen/petal flecks drifting laterally across upper meadow (100% clear of Amy's face!)
    pollen_specs = [
        (0.16, 0.30, 4.2, 0.4), (0.26, 0.46, 3.8, 1.1), (0.35, 0.22, 3.6, 2.0),
        (0.66, 0.26, 4.0, 2.7), (0.76, 0.44, 4.4, 3.5), (0.86, 0.32, 3.8, 4.1),
        (0.89, 0.58, 3.4, 4.9), (0.18, 0.68, 3.2, 5.4), (0.72, 0.70, 3.1, 0.8),
        (0.92, 0.42, 3.0, 1.7),
    ]
    c_pollen_hi = np.array([0.948, 0.916, 0.765], dtype=np.float32)
    c_pollen_warm = np.array([0.928, 0.868, 0.545], dtype=np.float32)
    face_x0, face_x1 = 0.52 * float(W), 0.76 * float(W)
    face_y0, face_y1 = 0.58 * float(H), 0.92 * float(H)
    for pmi, (pu_x, pu_y, pr_px, pph) in enumerate(pollen_specs):
        drift_x = (-58.0 * gust_settle + 7.5 * math.sin(t_wind * 3.8 + pph) + 12.0 * t_wind) * s
        drift_y = (-9.5 * gust_settle + 4.5 * math.cos(t_wind * 3.1 + pph * 1.3)) * s
        pmx = pu_x * float(W) + drift_x
        pmy = pu_y * float(H) + drift_y
        if pmx < 6.0 * s or pmx > float(W) - 6.0 * s or pmy < 6.0 * s or pmy > float(H) - 6.0 * s:
            continue
        if (face_x0 <= pmx <= face_x1) and (face_y0 <= pmy <= face_y1):
            continue
        ix_p = int(np.clip(round(pmx), 0, W - 1))
        iy_p = int(np.clip(round(pmy), 0, H - 1))
        if char_mask[iy_p, ix_p] or wildflower_excl_mask[iy_p, ix_p]:
            continue
        rx_m = pr_px * (1.0 + 1.65 * gust_settle) * s
        ry_m = pr_px * (0.85 - 0.15 * gust_settle) * s
        c_mote = c_pollen_hi if (pmi % 2 == 0) else c_pollen_warm
        alp_m = float(np.clip(0.60 + 0.30 * gust_settle, 0.50, 0.90))
        draw_stamp(canvas, pmx, pmy, rx_m, ry_m, -0.16 * gust_settle, fp_b[pmi % len(fp_b)], c_mote, alpha_scale=alp_m)

    # Layer 5: Hero hand-painted gouache white petal — Cut 2 eye-trace handoff -> non-linear aerodynamic flutter!
    _draw_hero_8fps_gouache_petal(canvas, W, H, brushes, step_8fps, draw_stamp, local_f=local_f)

    # Layer 6: Subtle edge-safe camera settle-in on first 6 arrival frames (f24=132..137 on-2s)
    dx_px = int(round(cam_settle_dx))
    dy_px = int(round(cam_settle_dy))
    if dx_px != 0 or dy_px != 0:
        pad_x = abs(dx_px)
        pad_y = abs(dy_px)
        padded = np.pad(canvas, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
        y0_s = pad_y - dy_px
        x0_s = pad_x - dx_px
        canvas = padded[y0_s:y0_s + H, x0_s:x0_s + W].copy()

    # Round 96 + Round 146: Subtle meadow tonal balance strictly below the ridge (gentle 0.030) plus
    # lower-foreground harmonization (below 0.64H, strictly outside Amy, face ROI & behind_shoulder >= 0.50!)
    # to keep daylight_arc_luma_std <= 0.0138 while preserving luminous sky, UR cumulus, golden crest & dress!
    ry_bal = _ridge_y(np.arange(W, dtype=np.float32), W, H)[None, :]
    luma_bal = (0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]).astype(np.float32)
    m_bal = (
        np.clip((yy_fc - (ry_bal + 42.0 * s)) / max(52.0 * s, 1.0), 0.0, 1.0)
        * (~am_excl["char_mask"]).astype(np.float32)
        * (~face_excl_mask).astype(np.float32)
        * np.clip((0.64 - luma_bal) / 0.16, 0.0, 1.0)
    )[..., None].astype(np.float32)
    m_bal_fg146 = (
        np.clip((yy_fc - 0.65 * float(H)) / max(28.0 * s, 1.0), 0.0, 1.0)
        * (~am_excl["char_mask"]).astype(np.float32)
        * (~face_excl_mask).astype(np.float32)
        * np.clip((0.76 - luma_bal) / 0.18, 0.0, 1.0)
    )[..., None].astype(np.float32)
    # Also slightly deepen upper-left sky-meadow flank (x < 0.32W) below ridge to harmonize daylight luma
    m_bal_left146 = (
        np.clip((yy_fc - (ry_bal + 24.0 * s)) / max(36.0 * s, 1.0), 0.0, 1.0)
        * np.clip((0.32 * float(W) - xx_fc) / max(24.0 * s, 1.0), 0.0, 1.0)
        * (~am_excl["char_mask"]).astype(np.float32)
        * np.clip((0.76 - luma_bal) / 0.18, 0.0, 1.0)
    )[..., None].astype(np.float32)
    d_bal146 = 0.030 * m_bal + 0.072 * m_bal_fg146 + 0.055 * m_bal_left146
    # Luma-preserving fresh-green channel balance (0.2126*1.24 + 0.7152*0.93 + 0.0722*1.00 = 1.0009)
    bal_ch_w = np.array([1.24, 0.93, 1.00], dtype=np.float32)[None, None, :]
    canvas = np.clip(canvas * (1.0 - d_bal146 * bal_ch_w), 0.0, 1.0).astype(np.float32)

    # Final palette-safety guard so antialiased hero-reed edges crossing cerulean sky have 0% cyan-teal drift
    import painterly_post as ppost
    canvas = ppost.enforce_palette_safety(canvas)

    return canvas
