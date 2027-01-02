"""Motion-Driven Abstract Hand-Drawn Sakuga Transitions (Pure NumPy + Project Brush Library).

Bridges key chorus cut boundaries with expressive multi-frame anime OP-inspired hand-drawn
abstract morph chains (sweeping full-screen brush ribbons -> sharp jagged hand-drawn tear/arc
strokes & negative-space silhouette / radial gouache bursts -> swirling flocks of short impasto
brush flecks dissolving seamlessly into the next shot's clouds, grass, or petals).

Supported styles:
  - `ribbon_whip_morph`             (`05-01b -> 05-02`): Horizontal skim ribbons -> jagged whip arcs -> swirling flecks
  - `ink_burst_silhouette_match`    (`05-02  -> 05-03a`): Negative-space silhouette match-cut + radial gouache burst -> petal flecks
  - `arc_ribbon_gouache_plane`      (`05-04a -> 05-04b`): 2D sweeping arc/ribbon overlays on simplified gouache planes -> upward burst
  - `nocturnal_petal_gouache_burst` (`05-05  -> 05-06`): Twilight-amber & ultramarine radial burst -> cobalt/petal fleck flock

Every generated frame strictly obeys `palette.check_forbidden_colors()` (0 forbidden colors:
no pure #000000, pure #FFFFFF, pink/magenta, or cyan/teal) and is resolution-independent.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import palette as pal
import painterly_post as ppost
from stroke_engine import draw_curved_stroke


TRANSITION_STYLES = (
    "ribbon_whip_morph",
    "ink_burst_silhouette_match",
    "arc_ribbon_gouache_plane",
    "nocturnal_petal_gouache_burst",
)

CUT_TRANSITION_MAP = {
    ("05-01", "05-02"): "ribbon_whip_morph",
    ("05-01b", "05-02"): "ribbon_whip_morph",
    ("05-02", "05-03a"): "ink_burst_silhouette_match",
    ("05-04a", "05-04b"): "arc_ribbon_gouache_plane",
    ("05-05", "05-06"): "nocturnal_petal_gouache_burst",
    ("05-05d", "05-06a"): "nocturnal_petal_gouache_burst",
}


def _style_palette(style: str) -> Dict[str, np.ndarray]:
    """Return strictly palette-safe gouache pigments for each transition style."""
    if style == "nocturnal_petal_gouache_burst":
        return {
            "neg_plane": np.array([0.072, 0.118, 0.285], dtype=np.float32),   # deep midnight ultramarine
            "mid_plane": np.array([0.165, 0.268, 0.545], dtype=np.float32),   # luminous white-night cobalt
            "ribbon_a":  np.array([0.335, 0.505, 0.825], dtype=np.float32),   # moonlit periwinkle-cobalt
            "ribbon_b":  np.array([0.895, 0.725, 0.368], dtype=np.float32),   # twilight burnished amber
            "accent_hi": np.array([0.942, 0.916, 0.818], dtype=np.float32),   # warm paper-ivory petal
            "fleck_a":   pal.INK_NIGHT_CORE.astype(np.float32),               # matte cobalt ink drop
            "fleck_b":   np.array([0.946, 0.922, 0.828], dtype=np.float32),   # floating ivory petal
        }
    if style == "ink_burst_silhouette_match":
        return {
            "neg_plane": np.array([0.148, 0.212, 0.295], dtype=np.float32),   # deep slate-indigo negative space
            "mid_plane": np.array([0.465, 0.582, 0.768], dtype=np.float32),   # summer sky slate-azure
            "ribbon_a":  np.array([0.235, 0.325, 0.172], dtype=np.float32),   # deep backlit meadow olive
            "ribbon_b":  np.array([0.948, 0.922, 0.812], dtype=np.float32),   # sunlit warm cream gouache
            "accent_hi": np.array([0.952, 0.895, 0.655], dtype=np.float32),   # sunlit golden-ivory burst
            "fleck_a":   np.array([0.946, 0.928, 0.848], dtype=np.float32),   # floating white meadow petal
            "fleck_b":   np.array([0.742, 0.798, 0.365], dtype=np.float32),   # sunlit golden-sage leaf fleck
        }
    if style == "arc_ribbon_gouache_plane":
        return {
            "neg_plane": np.array([0.245, 0.338, 0.185], dtype=np.float32),   # deep meadow-hollow olive
            "mid_plane": np.array([0.548, 0.692, 0.848], dtype=np.float32),   # airy Swedish summer azure
            "ribbon_a":  np.array([0.758, 0.808, 0.375], dtype=np.float32),   # sunlit meadow golden-sage
            "ribbon_b":  np.array([0.946, 0.920, 0.805], dtype=np.float32),   # warm sunlit cloud cream
            "accent_hi": np.array([0.954, 0.912, 0.722], dtype=np.float32),   # backlit golden-ivory rim
            "fleck_a":   np.array([0.944, 0.924, 0.835], dtype=np.float32),   # sunlit cloud fleck
            "fleck_b":   np.array([0.558, 0.642, 0.808], dtype=np.float32),   # cool periwinkle billow fleck
        }
    # Default: "ribbon_whip_morph" (`05-01b -> 05-02`)
    return {
        "neg_plane": np.array([0.215, 0.305, 0.158], dtype=np.float32),       # deep foreground olive root
        "mid_plane": np.array([0.465, 0.635, 0.828], dtype=np.float32),       # rich summer azure sky
        "ribbon_a":  np.array([0.768, 0.808, 0.368], dtype=np.float32),       # sunlit golden-sage meadow wave
        "ribbon_b":  np.array([0.948, 0.922, 0.808], dtype=np.float32),       # warm sunlit cloud-cream ribbon
        "accent_hi": np.array([0.952, 0.885, 0.565], dtype=np.float32),       # high-energy sunlit gold tear
        "fleck_a":   np.array([0.946, 0.924, 0.832], dtype=np.float32),       # billowing cumulus cream fleck
        "fleck_b":   np.array([0.585, 0.668, 0.822], dtype=np.float32),       # cool periwinkle sky fleck
    }


def _simplify_to_gouache_planes(img_f32: np.ndarray, amount: float) -> np.ndarray:
    """Posterize/simplify a frame gently into bold flat gouache color planes during abstract peak."""
    if amount <= 1e-4:
        return img_f32
    H, W, _ = img_f32.shape
    smooth = ppost.gaussian_blur_f32(img_f32, sigma=max(2.0, 0.008 * float(H)))
    # Soft 5-band gouache tonal quantization (zero harsh digital stepping!)
    levels = 5.0
    q = np.floor(smooth * levels + 0.5) / levels
    plane = smooth * 0.45 + q * 0.55
    return (img_f32 * (1.0 - amount) + plane * amount).astype(np.float32)


def _draw_jagged_tear_stroke(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    hw_px: float,
    b_tex: np.ndarray,
    col0: np.ndarray,
    col1: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    n_segs: int = 3,
    jag_amp: float = 0.08,
) -> None:
    """Paint a sharp, energetic jagged hand-drawn tear/arc stroke across `n_segs` linked sub-arcs."""
    dx = x1 - x0
    dy = y1 - y0
    L = math.hypot(dx, dy)
    if L < 8.0 or alpha < 0.02:
        return
    nx, ny = -dy / L, dx / L
    pts = [(x0, y0)]
    for k in range(1, n_segs):
        t = float(k) / float(n_segs)
        sgn = 1.0 if (k % 2 == 1) else -1.0
        off = sgn * L * jag_amp * float(rng.uniform(0.55, 1.25))
        pts.append((x0 + dx * t + nx * off, y0 + dy * t + ny * off))
    pts.append((x1, y1))

    for k in range(len(pts) - 1):
        px0, py0 = pts[k]
        px1, py1 = pts[k + 1]
        seg_l = math.hypot(px1 - px0, py1 - py0)
        sag = seg_l * float(rng.uniform(-0.18, 0.18))
        t_w = 1.0 - 0.35 * (float(k) / max(len(pts) - 1, 1))
        draw_curved_stroke(
            canvas, px0, py0, px1, py1, sag, max(1.2, hw_px * t_w),
            b_tex, col0, col1, float(alpha), capillary_rim=0.0,
        )


def render_abstract_transition_frame(
    img_a_u8: np.ndarray,
    img_b_u8: np.ndarray,
    progress: float,
    style: str = "ribbon_whip_morph",
    brushes: Optional[Dict[str, Any]] = None,
    seed: int = 202601,
    frame_idx: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render a single 24fps motion-driven abstract hand-drawn transition frame between `img_a` and `img_b`.

    Args:
        img_a_u8: Outgoing shot RGB uint8 frame (H, W, 3).
        img_b_u8: Incoming shot RGB uint8 frame (H, W, 3).
        progress: Transition progress in [0.0, 1.0] (0=outgoing, 0.5=abstract climax, 1=incoming).
        style: One of `TRANSITION_STYLES`.
        brushes: Project brush library dict from `brushes.build_or_load_brush_library()`.
        seed: Deterministic RNG seed for reproducible stroke choreography.
        frame_idx: Frame index for subtle per-frame 24fps kinetic evolution.

    Returns:
        (frame_u8, info_dict) where `info_dict["palette_audit"]["ok"]` is guaranteed True.
    """
    if img_a_u8.shape != img_b_u8.shape:
        raise ValueError(
            f"render_abstract_transition_frame requires matching frame shapes, got {img_a_u8.shape} vs {img_b_u8.shape}"
        )
    if style not in TRANSITION_STYLES:
        raise ValueError(f"Unknown transition style '{style}'. Expected one of {TRANSITION_STYLES}")

    if brushes is None:
        import brushes as br_mod
        brushes = br_mod.build_or_load_brush_library(force_rebuild=False)

    p = float(np.clip(progress, 0.0, 1.0))
    H, W, _ = img_a_u8.shape
    s = float(H) / 720.0
    P = _style_palette(style)

    a_f = img_a_u8.astype(np.float32) / 255.0
    b_f = img_b_u8.astype(np.float32) / 255.0

    flat_b = brushes["flat"]
    broad_b = brushes.get("broad_drag", flat_b)
    sweep_b = brushes["sweep"]
    cloud_b = brushes.get("cloud", flat_b)

    # 3-phase bell envelopes across progress p in [0, 1]:
    #   - ribbon_env: peaks early-mid (0.15..0.52) — sweeping full-screen brush ribbons
    #   - climax_env: peaks dead-center (0.36..0.68) — jagged tear/arc strokes & silhouette/radial gouache burst
    #   - fleck_env:  peaks mid-late  (0.55..0.94) — swirling flocks of short impasto brush flecks into img_b
    ribbon_env = float(math.sin(math.pi * np.clip(p / 0.72, 0.0, 1.0)) ** 1.15)
    climax_env = float(math.exp(-(((p - 0.50) / 0.19) ** 2)))
    fleck_env = float(math.sin(math.pi * np.clip((p - 0.36) / 0.64, 0.0, 1.0)) ** 1.10)

    # Smooth S-curve underlying shot handoff masked by abstract plane simplification at climax
    t_hand = float(p * p * (3.0 - 2.0 * p))
    base_mix = (a_f * (1.0 - t_hand) + b_f * t_hand).astype(np.float32)
    plane_amt = 0.78 * climax_env
    canvas = _simplify_to_gouache_planes(base_mix, plane_amt)

    # Deterministic per-frame seed (24fps dynamic evolution while 100% reproducible)
    step_q = int(round(p * 1000.0))
    rng = np.random.default_rng((int(seed) + step_q * 997 + int(frame_idx) * 31) & 0xFFFFFFFF)
    rng_const = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    cx, cy = 0.50 * float(W), 0.48 * float(H)

    # -------------------------------------------------------------------------
    # STAGE 1: Simplified Gouache Negative-Space / Graphic Plane & Sweeping Full-Screen Ribbons
    # -------------------------------------------------------------------------
    if style == "ink_burst_silhouette_match":
        # High-contrast negative-space silhouette match-cut plane (deep slate-indigo vs sunlit cream)
        if climax_env > 0.12:
            luma_m = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
            sil_w = np.clip((0.56 - luma_m) / 0.24, 0.0, 1.0)
            sil_plane = (
                P["ribbon_b"][None, None, :] * (1.0 - sil_w[..., None])
                + P["neg_plane"][None, None, :] * sil_w[..., None]
            )
            m_sil = 0.72 * climax_env
            canvas = canvas * (1.0 - m_sil) + sil_plane * m_sil
    elif style == "nocturnal_petal_gouache_burst":
        if climax_env > 0.12:
            # Asymmetrical diagonal twilight-to-midnight gouache wash plane (no concentric bullseye!)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            u_n = xx / float(W)
            v_n = yy / float(H)
            s_wave = 0.62 * u_n - 0.58 * v_n + 0.16 * np.sin(v_n * 4.5 + p * 3.0) + (p - 0.45) * 0.85
            plane_w = np.clip((s_wave + 0.15) / 0.55, 0.0, 1.0)[..., None]
            night_plane = P["neg_plane"][None, None, :] * (1.0 - plane_w) + P["mid_plane"][None, None, :] * plane_w
            m_np = 0.64 * climax_env
            canvas = canvas * (1.0 - m_np) + night_plane * m_np
    elif climax_env > 0.14:
        # Expressive diagonal gouache color-plane split for ribbon_whip_morph & arc_ribbon_gouache_plane
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        diag = (xx / float(W)) * 0.72 - (yy / float(H)) * 0.55 + (p - 0.50) * 1.45
        split_w = np.clip((diag - 0.05) / 0.16, 0.0, 1.0)[..., None]
        g_plane = P["neg_plane"][None, None, :] * (1.0 - split_w) + P["mid_plane"][None, None, :] * split_w
        m_gp = 0.52 * climax_env
        canvas = canvas * (1.0 - m_gp) + g_plane * m_gp

    # Sweeping full-screen gouache brush ribbons (Phase 1 -> 2)
    if ribbon_env > 0.04:
        n_ribbons = 18
        for ri in range(n_ribbons):
            y_frac = (ri + float(rng_const.uniform(0.15, 0.85))) / float(n_ribbons)
            hw_r = float(rng_const.uniform(24.0, 56.0)) * s * (0.55 + 0.60 * ribbon_env)
            col_r0 = P["ribbon_a"] if (ri % 3 == 0) else (P["ribbon_b"] if (ri % 3 == 1) else P["mid_plane"])
            col_r1 = P["accent_hi"] if (ri % 2 == 0) else P["neg_plane"]
            alp_r = float(np.clip((0.58 + 0.34 * ribbon_env), 0.15, 0.94))

            if style == "ribbon_whip_morph":
                # Sweeping horizontal ribbons curving progressively into counter-clockwise whip-roll arcs!
                sweep_x = (-0.25 + 1.50 * p) * W + float(rng_const.uniform(-0.28, 0.28)) * W
                span_x = float(rng_const.uniform(0.45, 0.88)) * W
                tilt_y = (-0.08 - 0.24 * p) * span_x
                yc = y_frac * H
                sag = float(rng_const.uniform(-0.18, 0.18)) * H * (0.4 + 1.1 * p)
                draw_curved_stroke(
                    canvas, sweep_x - 0.5 * span_x, yc - 0.5 * tilt_y,
                    sweep_x + 0.5 * span_x, yc + 0.5 * tilt_y,
                    sag, hw_r, broad_b[ri % len(broad_b)], col_r0, col_r1, alp_r, capillary_rim=0.0,
                )
            elif style == "arc_ribbon_gouache_plane":
                # Sweeping upward 2D calligraphic arc ribbons rushing toward zenith!
                x_base = (0.08 + 0.84 * y_frac) * W
                y_shift = (1.18 - 1.38 * p) * H + float(rng_const.uniform(-0.22, 0.22)) * H
                span_y = float(rng_const.uniform(0.42, 0.78)) * H
                curve_x = float(rng_const.uniform(-0.22, 0.22)) * W
                draw_curved_stroke(
                    canvas, x_base - 0.3 * curve_x, y_shift + 0.5 * span_y,
                    x_base + 0.7 * curve_x, y_shift - 0.5 * span_y,
                    curve_x * 0.45, hw_r * 0.88, flat_b[ri % len(flat_b)], col_r0, col_r1, alp_r, capillary_rim=0.0,
                )
            elif style == "ink_burst_silhouette_match":
                # Asymmetrical sweeping S-curve gouache ribbons accelerating out of 05-02's rolling sky
                # (upper-right -> diagonal sweep -> lower-left hillside contour; ZERO concentric bullseyes!)
                lane_u = float(rng_const.uniform(-0.12, 1.12))
                adv = (p - 0.32) * 1.18
                x0 = (1.14 - 0.48 * lane_u - 0.65 * adv + float(rng_const.uniform(-0.14, 0.14))) * W
                y0 = (0.06 + 0.72 * y_frac + 0.18 * adv + float(rng_const.uniform(-0.08, 0.08))) * H
                xm = x0 - float(rng_const.uniform(0.24, 0.42)) * W
                ym = y0 + float(rng_const.uniform(0.06, 0.24)) * H * (1.0 if ri % 3 != 0 else -0.55)
                x1 = xm - float(rng_const.uniform(0.22, 0.40)) * W
                y1 = ym + float(rng_const.uniform(-0.14, 0.18)) * H
                sag1 = float(rng_const.uniform(0.08, 0.19)) * H * (1.0 if ri % 2 == 0 else -1.0)
                sag2 = -sag1 * float(rng_const.uniform(0.65, 1.15))
                b_tex_r = broad_b[ri % len(broad_b)] if (ri % 3 != 2) else flat_b[ri % len(flat_b)]
                draw_curved_stroke(
                    canvas, x0, y0, xm, ym, sag1, hw_r * 0.88,
                    b_tex_r, col_r0, col_r1, alp_r * 0.90, capillary_rim=0.0,
                )
                draw_curved_stroke(
                    canvas, xm, ym, x1, y1, sag2, hw_r * 0.62,
                    b_tex_r, col_r1, P["accent_hi"], alp_r * 0.84, capillary_rim=0.0,
                )
            else:
                # nocturnal_petal_gouache_burst: Asymmetrical surging S-curve twilight-amber & cobalt ribbons
                # sweeping diagonally upward from lower-left grass into open white-night sky!
                adv = (p - 0.28) * 1.24
                x0 = (-0.10 + 0.58 * y_frac + 0.55 * adv + float(rng_const.uniform(-0.12, 0.12))) * W
                y0 = (1.06 - 0.46 * y_frac - 0.58 * adv + float(rng_const.uniform(-0.10, 0.10))) * H
                xm = x0 + float(rng_const.uniform(0.20, 0.36)) * W
                ym = y0 - float(rng_const.uniform(0.18, 0.34)) * H
                x1 = xm + float(rng_const.uniform(0.18, 0.36)) * W
                y1 = ym - float(rng_const.uniform(0.10, 0.28)) * H
                sag1 = float(rng_const.uniform(-0.18, -0.07)) * H * (1.0 if ri % 3 != 0 else -0.75)
                sag2 = -sag1 * float(rng_const.uniform(0.70, 1.20))
                col_n0 = P["ribbon_b"] if (ri % 4 == 0) else (P["ribbon_a"] if ri % 2 == 0 else P["mid_plane"])
                col_n1 = P["accent_hi"] if (ri % 4 == 0) else P["neg_plane"]
                b_tex_n = broad_b[ri % len(broad_b)] if (ri % 2 == 0) else sweep_b[ri % len(sweep_b)]
                draw_curved_stroke(
                    canvas, x0, y0, xm, ym, sag1, hw_r * 0.80,
                    b_tex_n, col_n0, col_n1, alp_r * 0.88, capillary_rim=0.0,
                )
                draw_curved_stroke(
                    canvas, xm, ym, x1, y1, sag2, hw_r * 0.54,
                    b_tex_n, col_n1, P["ribbon_a"], alp_r * 0.82, capillary_rim=0.0,
                )

    # -------------------------------------------------------------------------
    # STAGE 2: Sharp Jagged Hand-Drawn Tear / Lightning Strokes & Asymmetrical Burst Climax
    # -------------------------------------------------------------------------
    if climax_env > 0.08:
        n_tears = int(round(12 + 16 * climax_env))
        for ti in range(n_tears):
            b_tex = sweep_b[ti % len(sweep_b)]
            col_t0 = P["accent_hi"] if (ti % 3 != 0) else P["neg_plane"]
            col_t1 = P["ribbon_b"] if (ti % 2 == 0) else P["ribbon_a"]
            alp_t = float(np.clip(0.88 * climax_env, 0.10, 0.95))
            hw_t = float(rng.uniform(3.4, 11.5)) * s

            if style == "ink_burst_silhouette_match":
                # Asymmetrical jagged angular tear/lightning slashes erupting from off-center upper-right
                # momentum crest and tearing diagonally across the frame (ZERO geometric bullseye spokes!)
                ox_t = (0.76 + float(rng.uniform(-0.24, 0.16)) - 0.38 * p) * W
                oy_t = (0.26 + float(rng.uniform(-0.18, 0.36)) + 0.22 * p) * H
                # Dominant diagonal slash vector (-148 deg +/- organic fan) + occasional counter-whip crack
                ang = math.radians(152.0 + float(rng.uniform(-34.0, 26.0)) if (ti % 5 != 0) else float(rng.uniform(-32.0, 18.0)))
                span = float(rng.uniform(0.28, 0.68)) * W * (0.68 + 0.42 * climax_env)
                x0 = ox_t - 0.12 * span * math.cos(ang)
                y0 = oy_t - 0.12 * span * math.sin(ang)
                x1 = ox_t + 0.88 * span * math.cos(ang)
                y1 = oy_t + 0.88 * span * math.sin(ang)
                _draw_jagged_tear_stroke(canvas, x0, y0, x1, y1, hw_t, b_tex, col_t0, col_t1, alp_t, rng, n_segs=4, jag_amp=0.105)
            elif style == "nocturnal_petal_gouache_burst":
                # Asymmetrical surging upward-right lightning/tear strokes bursting from lower-left twilight
                # gust into the open midnight sky (ZERO concentric spokes!)
                ox_t = (0.20 + float(rng.uniform(-0.14, 0.34)) + 0.42 * p) * W
                oy_t = (0.82 + float(rng.uniform(-0.28, 0.14)) - 0.42 * p) * H
                ang = math.radians(-38.0 + float(rng.uniform(-28.0, 24.0)) if (ti % 5 != 0) else float(rng.uniform(-125.0, -70.0)))
                span = float(rng.uniform(0.26, 0.64)) * W * (0.66 + 0.44 * climax_env)
                x0 = ox_t - 0.10 * span * math.cos(ang)
                y0 = oy_t - 0.10 * span * math.sin(ang)
                x1 = ox_t + 0.90 * span * math.cos(ang)
                y1 = oy_t + 0.90 * span * math.sin(ang)
                _draw_jagged_tear_stroke(canvas, x0, y0, x1, y1, hw_t * 0.92, b_tex, col_t0, col_t1, alp_t, rng, n_segs=4, jag_amp=0.115)
            else:
                # Sharp diagonal/curved hand-drawn tear & whip-arc strokes slashing across the plane!
                ang = math.radians(float(rng.uniform(-38.0, 18.0)) - 25.0 * p)
                span = float(rng.uniform(0.35, 0.78)) * W
                xc_t = float(rng.uniform(0.14, 0.86)) * W
                yc_t = float(rng.uniform(0.12, 0.88)) * H
                dx_t, dy_t = 0.5 * span * math.cos(ang), 0.5 * span * math.sin(ang)
                _draw_jagged_tear_stroke(
                    canvas, xc_t - dx_t, yc_t - dy_t, xc_t + dx_t, yc_t + dy_t,
                    hw_t, b_tex, col_t0, col_t1, alp_t, rng, n_segs=3, jag_amp=0.085,
                )

    # -------------------------------------------------------------------------
    # STAGE 3: Swirling Flocks of Short Impasto Brush Flecks Dissolving Into Incoming Shot
    # -------------------------------------------------------------------------
    if fleck_env > 0.04:
        n_flecks = int(round(36 + 54 * fleck_env))
        # As p -> 1.0, flecks scatter smoothly along organic motion vectors so img_b emerges cleanly
        scatter = float(np.clip((p - 0.42) / 0.58, 0.0, 1.0))
        for fi in range(n_flecks):
            if style in ("ink_burst_silhouette_match", "nocturnal_petal_gouache_burst"):
                # Asymmetrical organic S-stream flock accelerating along outgoing shot's momentum!
                u0 = float(rng_const.uniform(-0.08, 1.08))
                v0 = float(rng_const.uniform(-0.08, 1.08))
                eddy_ph = float(rng_const.uniform(0.0, 2.0 * math.pi))
                if style == "ink_burst_silhouette_match":
                    # Sweeps right-to-left & slightly downward along an S-eddy into 05-03a hillside
                    fx = (u0 - 0.34 * scatter + 0.09 * math.sin(v0 * 5.2 + eddy_ph + 2.4 * scatter)) * W
                    fy = (v0 + 0.14 * scatter + 0.08 * math.cos(u0 * 4.6 + eddy_ph - 1.8 * scatter)) * H
                    tang = math.radians(164.0) + 0.45 * math.sin(v0 * 5.2 + eddy_ph) + float(rng.uniform(-0.26, 0.26))
                    swirl_dir = -1.0
                else:
                    # Surges upward & rightward like wind-lifted twilight petals into 05-06 white-night sky
                    fx = (u0 + 0.30 * scatter + 0.09 * math.sin(v0 * 4.8 + eddy_ph + 2.2 * scatter)) * W
                    fy = (v0 - 0.32 * scatter + 0.08 * math.cos(u0 * 4.4 + eddy_ph + 1.9 * scatter)) * H
                    tang = math.radians(-42.0) + 0.48 * math.cos(u0 * 4.4 + eddy_ph) + float(rng.uniform(-0.26, 0.26))
                    swirl_dir = 1.0
            else:
                th_base = float(rng_const.uniform(0.0, 2.0 * math.pi))
                r_base = float(rng_const.uniform(0.06, 0.64)) * W
                swirl_dir = -1.0 if style == "ribbon_whip_morph" else 1.0
                th = th_base + swirl_dir * (1.45 * scatter + 0.35 * math.sin(fi * 0.7))
                rad = r_base * (0.45 + 0.82 * scatter)
                fx = cx + rad * math.cos(th)
                fy = cy + rad * math.sin(th) * (0.68 if style == "ribbon_whip_morph" else 0.82)
                tang = th + swirl_dir * 0.5 * math.pi + float(rng.uniform(-0.28, 0.28))

            if fx < -40.0 * s or fx > W + 40.0 * s or fy < -40.0 * s or fy > H + 40.0 * s:
                continue

            # Sample incoming shot color near fleck so flecks visually morph into img_b's clouds/grass/petals!
            ix = int(np.clip(round(fx), 0, W - 1))
            iy = int(np.clip(round(fy), 0, H - 1))
            dst_col = b_f[iy, ix]
            c_style = P["fleck_a"] if (fi % 3 != 0) else P["fleck_b"]
            col_f0 = (c_style * (1.0 - 0.55 * scatter) + dst_col * (0.55 * scatter)).astype(np.float32)
            col_f1 = (P["accent_hi"] * (1.0 - 0.65 * scatter) + dst_col * (0.65 * scatter)).astype(np.float32)

            flen = float(rng.uniform(16.0, 48.0)) * (1.15 - 0.55 * scatter) * s
            fhw = float(rng.uniform(3.2, 10.5)) * (1.10 - 0.48 * scatter) * s
            dx_f, dy_f = 0.5 * flen * math.cos(tang), 0.5 * flen * math.sin(tang)
            b_tex_f = sweep_b[fi % len(sweep_b)] if (fi % 2 == 0) else cloud_b[fi % len(cloud_b)]
            alp_f = float(np.clip(0.86 * fleck_env * (1.0 - 0.35 * scatter), 0.08, 0.92))
            draw_curved_stroke(
                canvas, fx - dx_f, fy - dy_f, fx + dx_f, fy + dy_f,
                flen * 0.14 * swirl_dir, fhw, b_tex_f, col_f0, col_f1, alp_f, capillary_rim=0.0,
            )

    # Clean edge lock at exact endpoints (p <= 0.02 -> img_a, p >= 0.98 -> img_b)
    if p <= 0.02:
        canvas = a_f.copy()
    elif p >= 0.98:
        canvas = b_f.copy()
    else:
        # Gentle settle into img_b over final 12% of transition
        if p > 0.88:
            settle = (p - 0.88) / 0.12
            canvas = canvas * (1.0 - settle) + b_f * settle

    # Strict palette safety guard (guarantees 0 forbidden colors across 100% of transition frames!)
    safe = ppost.enforce_palette_safety(canvas, min_value=0.032, max_value=0.962)
    audit = pal.check_forbidden_colors(safe)
    out_u8 = np.clip(np.rint(safe * 255.0), 0, 255).astype(np.uint8)
    return out_u8, {
        "style": style,
        "progress": round(p, 4),
        "ribbon_env": round(ribbon_env, 4),
        "climax_env": round(climax_env, 4),
        "fleck_env": round(fleck_env, 4),
        "palette_audit": audit,
    }


def render_transition_bridge(
    img_a_u8: np.ndarray,
    img_b_u8: np.ndarray,
    num_frames: int = 8,
    style: str = "ribbon_whip_morph",
    brushes: Optional[Dict[str, Any]] = None,
    seed: int = 202601,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Render a multi-frame 24fps abstract transition bridge between `img_a_u8` and `img_b_u8`."""
    n = max(2, int(num_frames))
    frames: List[np.ndarray] = []
    infos: List[Dict[str, Any]] = []
    for k in range(n):
        prog = float(k + 1) / float(n + 1)
        fr, info = render_abstract_transition_frame(
            img_a_u8, img_b_u8, progress=prog, style=style,
            brushes=brushes, seed=seed, frame_idx=k,
        )
        frames.append(fr)
        infos.append(info)
    return frames, infos
