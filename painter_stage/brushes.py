"""Section 7.1: Strassmann (1986) Hairy Brushes procedural brush library.
Generates 10 crisp high-resolution variants for each of the 5 required brush families:
  - sweep        (扫笔: grass blades/tufts - wide root, tapered dry-brush tip)
  - flat         (铺笔: sky, clouds, far ground, canopy - wide gouache flat brush with bristle ends)
  - drag_strands (拖丝: fast motion tail - solid head splitting into parallel dry-brush strands)
  - ink_drop     (墨点: irregular solid ink splatter with darker pooled rim, never star/glow)
  - petal        (花瓣: curved single wildflower petal + 5-petal flat bloom stamps)
No isotropic random noise masquerading as dry brush — strictly directional bristle ink-depletion!
"""
import os
import math
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
BRUSH_CACHE = os.path.join(ROOT, "painter_stage", "brushes_cache")


def _smooth_1d_noise(n, freq, rng):
    """Smooth band-limited 1D signal via cosine interpolation."""
    knots = max(3, int(freq) + 2)
    vals = rng.uniform(0.0, 1.0, knots)
    xs = np.linspace(0.0, knots - 2, n)
    i0 = np.floor(xs).astype(np.int32)
    f = xs - i0
    f = 0.5 - 0.5 * np.cos(math.pi * f)
    return vals[i0] * (1.0 - f) + vals[i0 + 1] * f


def _paper_tooth_2d(H, W, rng):
    """Directional fine paper-tooth grain (subtle woven cold-press tooth, never muddy blotches)."""
    # Multi-scale smooth paper grain
    g1 = rng.uniform(0.0, 1.0, (max(4, H // 4), max(4, W // 4))).astype(np.float32)
    g2 = rng.uniform(0.0, 1.0, (max(8, H // 2), max(8, W // 2))).astype(np.float32)
    # Bilinear upsample via PIL for fast smooth tooth
    p1 = np.array(Image.fromarray((g1 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    p2 = np.array(Image.fromarray((g2 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    return 0.62 * p1 + 0.38 * p2


def generate_hairy_ribbon(H, W, rng, mode="sweep"):
    """Strassmann-style bristle simulation along u in [0, 1] (left->right) and v in [-1, 1] (top->bottom).
    Returns (alpha [H, W] in [0, 1], val_mod [H, W] in [-1, 1] representing internal pigment-ridge
    thickness / light-catch across bristle bundles so overlapping paint blocks NEVER look like flat fill!).
    """
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]      # (1, W)
    v = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]     # (H, 1)
    canvas = np.zeros((H, W), dtype=np.float32)
    val_map = np.zeros((H, W), dtype=np.float32)
    tooth = _paper_tooth_2d(H, W, rng)

    if mode == "sweep":
        # Grass sweep brush: organic chiseled root tapering into dynamic dry-brush tip with bristle ridges
        n_clumps = int(rng.integers(5, 8))
        clump_centers = np.linspace(-0.76, 0.76, n_clumps) + rng.uniform(-0.08, 0.08, n_clumps)
        n_bristles = 40
        env_start = np.clip(u / 0.10, 0.0, 1.0) ** 0.55
        taper_pow = float(rng.uniform(0.78, 1.15))
        env_width = env_start * np.clip(1.0 - 0.89 * (u ** taper_pow), 0.07, 1.0)

        for b in range(n_bristles):
            cid = b % n_clumps
            v0 = float(np.clip(clump_centers[cid] + rng.normal(0.0, 0.08), -0.90, 0.90))
            wiggle = rng.uniform(-0.045, 0.045) * np.sin(math.pi * u * rng.uniform(1.0, 2.0) + rng.uniform(0, 6.28))
            v_track = v0 * env_width + wiggle * (0.3 + 0.7 * u)

            bw = float(rng.uniform(0.042, 0.082)) * (1.0 - 0.42 * u)
            cross = np.clip(1.0 - np.abs(v - v_track) / (bw + 1e-5), 0.0, 1.0)
            cross = cross * cross * (3.0 - 2.0 * cross)

            core_bias = 1.0 - 0.42 * abs(v0)
            ink_init = float(rng.uniform(0.70, 1.18)) * core_bias
            u_start = float(rng.uniform(0.0, 0.07)) * (0.35 + abs(v0))
            depletion = (np.maximum(u - u_start, 0.0) ** float(rng.uniform(1.15, 1.60))) * float(rng.uniform(0.72, 1.28))
            ink_rem = ink_init - depletion

            tooth_thresh = 0.22 + 0.48 * tooth
            deposit = np.clip((ink_rem - tooth_thresh * (0.25 + 0.95 * u)) * 3.8, 0.0, 1.0)
            heel = np.clip((u - u_start) / 0.04, 0.0, 1.0)
            tip_fade = np.clip((1.0 - u) / 0.045, 0.0, 1.0)
            stroke_b = cross * deposit * heel * tip_fade
            # Bristle ridge tone variation (some bristle tracks catch light, others dip slightly deeper!)
            b_tone = float(rng.uniform(-0.85, 0.95))
            val_map = np.where(stroke_b > canvas, b_tone, val_map)
            canvas = np.maximum(canvas, stroke_b)

        core_body = np.clip(1.0 - (np.abs(v) / (0.72 * env_width + 1e-5)) ** 4, 0.0, 1.0)
        core_u = np.clip((u - 0.025) / 0.055, 0.0, 1.0) * np.clip((0.50 - u) / 0.28, 0.0, 1.0)
        canvas = np.maximum(canvas, core_body * core_u * 0.92)
        val_map = val_map * 0.65 + (tooth - 0.5) * 0.55

    elif mode == "flat":
        # Authentic Loaded Hog-Bristle Flat Gouache Brush (Strassmann 1986 + Reference Screenshots):
        # ZERO soft airbrush oval blur! ZERO uniform mechanical comb teeth!
        # Built from 6-8 organically grouped bristle bundles of varied width & length,
        # chiseled angled touch-down, crisp paper-tooth bite, 2-3 narrow dry-brush splits inside body,
        # irregular clustered dry-brush lift-off at tail, and strong pigment-ridge val_mod!
        chisel_L = float(rng.uniform(-0.08, 0.08))
        chisel_R = float(rng.uniform(-0.10, 0.10))
        u_L_base = 0.035 + chisel_L * v
        # Slight organic curve along top/bottom brush silhouette (not rigid rectangle, not blurry pill!)
        edge_wave = 0.055 * _smooth_1d_noise(W, 3.0, rng)[None, :]
        # Crisp chiseled bristle-clump layout across v in [-0.88, 0.88]
        n_clumps = int(rng.integers(6, 9))
        clump_edges = np.linspace(-0.88, 0.88, n_clumps + 1)
        clump_edges[1:-1] += rng.uniform(-0.06, 0.06, n_clumps - 1)
        # Pick 1-2 subtle internal dry-split gaps between clumps so big strokes ALWAYS read as real bristles!
        dry_gap_clumps = set(rng.choice(np.arange(1, n_clumps - 1), size=int(rng.integers(1, 3)), replace=False).tolist())

        bundle_ridge = np.zeros((H, W), dtype=np.float32)
        for ci in range(n_clumps):
            va, vb = float(clump_edges[ci]), float(clump_edges[ci + 1])
            vc = 0.5 * (va + vb)
            cw = max(0.08, 0.5 * (vb - va))
            # Each clump has its own organic ink-load length (irregular clustered lift-off, NOT uniform comb!)
            is_outer = (ci == 0 or ci == n_clumps - 1)
            clump_end = float(rng.uniform(0.74, 0.90)) if is_outer else float(rng.uniform(0.78, 0.99))
            clump_end = np.clip(clump_end + chisel_R * vc, 0.68, 0.99)
            clump_start = float(rng.uniform(0.0, 0.045)) + (0.03 if is_outer else 0.0)
            clump_tone = float(rng.uniform(-1.0, 1.0))

            # Populate 4-6 crisp Strassmann bristles inside this organic clump
            n_sub = int(rng.integers(4, 7))
            for si in range(n_sub):
                frac = (si + 0.5) / n_sub
                # Slight pinch if adjacent to dry_gap_clumps -> creates authentic hairline dry-brush露底!
                gap_shrink = 0.80 if (ci in dry_gap_clumps) else 0.98
                v_b = va + (vb - va) * (0.5 + (frac - 0.5) * gap_shrink) + float(rng.uniform(-0.015, 0.015))
                wiggle = float(rng.uniform(-0.028, 0.028)) * np.sin(math.pi * u * float(rng.uniform(1.0, 1.8)) + float(rng.uniform(0, 6.28)))
                v_track = v_b + wiggle + edge_wave * (0.5 if is_outer else 0.2)
                bw = float(rng.uniform(0.042, 0.085)) * (1.0 - 0.22 * (u ** 1.4))
                # Sharp crisp bristle edge (power-steepened, NEVER soft airbrush halo!)
                cross = np.clip((1.0 - np.abs(v - v_track) / (bw + 1e-5)) * 2.2, 0.0, 1.0)
                cross = cross * cross * (3.0 - 2.0 * cross)

                u_s = u_L_base + clump_start + float(rng.uniform(0.0, 0.03))
                u_e = clump_end + float(rng.uniform(-0.08, 0.04))
                u_e = float(np.clip(u_e, 0.62, 0.995))

                # Crisp Strassmann ink depletion along u: solid saturated paint on first 65%,
                # then crisp paper-tooth dry-brush break-up (露底) on trailing 35%!
                t_b = np.clip((u - u_s) / np.maximum(u_e - u_s, 0.25), 0.0, 1.2)
                ink_rem = 1.18 - 1.12 * (np.maximum(0.0, t_b) ** float(rng.uniform(1.55, 2.25)))
                # Dry-brush threshold: crisp bite against paper tooth!
                dry_thresh = (0.14 + 0.52 * tooth) * (0.12 + 0.98 * np.clip((t_b - 0.32) / 0.68, 0.0, 1.0))
                if ci in dry_gap_clumps and si in (0, n_sub - 1):
                    dry_thresh += 0.22 * tooth
                deposit = np.clip((ink_rem - dry_thresh) * 5.8, 0.0, 1.0)
                lead = np.clip((u - u_s) / 0.022, 0.0, 1.0)
                trail_cap = np.clip((u_e - u) / 0.025, 0.0, 1.0)

                sb = cross * deposit * lead * trail_cap
                b_tone = 0.65 * clump_tone + 0.35 * float(rng.uniform(-1.0, 1.0))
                val_map = np.where(sb > canvas, b_tone, val_map)
                bundle_ridge = np.where(sb > canvas, b_tone, bundle_ridge)
                canvas = np.maximum(canvas, sb)

        # Solid loaded gouache core in the leading 52% ONLY (leaves trailing 48% & outer edges 100% crisp dry bristles!)
        core_v = np.clip((0.76 - np.abs(v)) / 0.10, 0.0, 1.0)
        core_u = np.clip((u - (u_L_base + 0.02)) / 0.025, 0.0, 1.0) * np.clip((0.56 - u + (tooth - 0.5) * 0.16) / 0.16, 0.0, 1.0)
        # Keep 1 narrow internal bristle split visible even inside the core!
        split_v = float(clump_edges[min(dry_gap_clumps)])
        split_notch = 1.0 - 0.62 * np.exp(-(((v - split_v) / 0.032) ** 2)) * np.clip((u - 0.18) / 0.25, 0.0, 1.0)
        canvas = np.maximum(canvas, core_v * core_u * split_notch * 0.95)
        val_map = bundle_ridge * 0.72 + (0.45 - u) * 0.24 + (tooth - 0.5) * 0.42

    elif mode == "drag_strands":
        # High-speed motion streak (Section 7.1 & 7.4, inspired by Reference Screenshot 4!):
        head_len = float(rng.uniform(0.18, 0.28))
        u_head = np.clip((u - 0.01) / head_len, 0.0, 1.5)
        nose_w = np.sqrt(np.clip(1.0 - np.maximum(0.0, 1.0 - u_head * 3.2) ** 2, 0.0, 1.0))
        head_v_half = 0.72 * nose_w * (1.0 - 0.18 * np.clip(u_head, 0.0, 1.0))
        jag = 0.07 * np.sin(v * math.pi * float(rng.uniform(5.0, 9.0)) + rng.uniform(0, 6.28))
        head_u_mask = np.clip((u - 0.01) / 0.025, 0.0, 1.0) * np.clip(((head_len + jag) - u) / 0.06, 0.0, 1.0)
        head_v_mask = np.clip(1.0 - (np.abs(v) / (head_v_half + 1e-4)) ** 4, 0.0, 1.0)
        canvas = np.maximum(canvas, head_u_mask * head_v_mask * 0.98)

        n_strands = int(rng.integers(6, 11))
        strand_vs = np.linspace(-0.74, 0.74, n_strands) + rng.uniform(-0.07, 0.07, n_strands)
        for s_idx in range(n_strands):
            sv = float(np.clip(strand_vs[s_idx], -0.84, 0.84))
            is_long = (s_idx in (n_strands // 2, n_strands // 2 - 1, 1, n_strands - 2)) and (rng.random() < 0.78)
            s_end = float(rng.uniform(0.75, 0.99)) if is_long else float(rng.uniform(0.34, 0.74))
            s_start = float(rng.uniform(0.05, 0.16)) + 0.06 * abs(sv)
            s_drift = float(rng.uniform(-0.05, 0.05)) * u
            t_s = np.clip((u - s_start) / max(s_end - s_start, 0.15), 0.0, 1.0)
            sw = float(rng.uniform(0.036, 0.074)) * (1.0 - 0.84 * (t_s ** 0.85))
            cross = np.clip(1.0 - np.abs(v - (sv + s_drift)) / (sw + 1e-5), 0.0, 1.0)
            cross = np.power(cross, 0.7)

            ink_rem = 1.06 - 0.92 * (t_s ** 1.45)
            skip = np.clip((ink_rem - tooth * (0.14 + 0.76 * t_s)) * 5.0, 0.0, 1.0)
            in_len = np.clip((u - s_start) / 0.03, 0.0, 1.0) * np.clip((s_end - u) / 0.04, 0.0, 1.0)
            canvas = np.maximum(canvas, cross * skip * in_len)

            if is_long and rng.random() < 0.65:
                sub_v = sv + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.045, 0.085))
                sub_end = min(0.99, s_end * float(rng.uniform(0.65, 1.05)))
                sub_t = np.clip((u - 0.14) / max(sub_end - 0.14, 0.1), 0.0, 1.0)
                sub_w = float(rng.uniform(0.016, 0.030)) * (1.0 - 0.8 * sub_t)
                sub_c = np.clip(1.0 - np.abs(v - sub_v) / (sub_w + 1e-5), 0.0, 1.0)
                sub_skip = np.clip(((0.92 - 0.88 * sub_t) - tooth * 0.70) * 5.0, 0.0, 1.0)
                sub_in = np.clip((u - 0.14) / 0.04, 0.0, 1.0) * np.clip((sub_end - u) / 0.03, 0.0, 1.0)
                canvas = np.maximum(canvas, sub_c * sub_skip * sub_in * 0.90)
        val_map = (tooth - 0.5) * 0.45

    return np.clip(canvas, 0.0, 1.0).astype(np.float32), np.clip(val_map, -1.0, 1.0).astype(np.float32)


def generate_cloud_brush(H, W, rng):
    """Round S2: Authentic Strassmann hog-bristle gouache cloud brush (matching static_01 / static_02!).
    - ZERO scalloped pillow blobs (anti_04)!
    - ZERO rigid vertical rectangular stair-step ends (Round S1)!
    - Bold opaque painterly gouache core with organically angled, multi-length bristle-bundle dry-brush
      feathers on the trailing edge AND softer staggered chiseled bristle entry on the leading edge.
    """
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    tooth_c = _paper_tooth_2d(H, W, rng)
    tooth_f = _paper_tooth_2d(H, W, rng)
    tooth = 0.58 * tooth_c + 0.42 * tooth_f

    canvas = np.zeros((H, W), dtype=np.float32)
    val_map = np.zeros((H, W), dtype=np.float32)

    # Organic gentle silhouette wave along top/bottom (smooth continuous contour so curved cloud domes NEVER stair-step!)
    n_clumps = int(rng.integers(7, 10))
    clump_edges = np.linspace(-0.88, 0.88, n_clumps + 1)
    clump_edges[1:-1] += rng.uniform(-0.045, 0.045, n_clumps - 1)
    chisel_L = float(rng.uniform(-0.12, 0.12))
    chisel_R = float(rng.uniform(-0.12, 0.12))
    edge_wave = 0.055 * _smooth_1d_noise(W, 3.5, rng)[None, :]
    # Continuous smooth organic leading & trailing contour waves across v (eliminates discrete clump stair-stepping!)
    lead_wave_v = (0.055 * (_smooth_1d_noise(H, 4.0, rng) - 0.5))[:, None]
    trail_wave_v = (0.065 * (_smooth_1d_noise(H, 4.5, rng) - 0.5))[:, None]
    abs_v = np.abs(v)
    u_s_cont = np.clip(0.06 + 0.16 * (abs_v ** 1.55) + chisel_L * v + lead_wave_v, 0.02, 0.34)
    u_e_cont = np.clip(0.94 - 0.20 * (abs_v ** 1.40) + chisel_R * v + trail_wave_v, 0.56, 0.985)

    for ci in range(n_clumps):
        va, vb = float(clump_edges[ci]), float(clump_edges[ci + 1])
        vc = 0.5 * (va + vb)
        abs_vc = abs(vc)
        clump_tone = float(rng.uniform(-0.85, 0.85))
        n_sub = int(rng.integers(5, 8))
        for si in range(n_sub):
            frac = (si + 0.5) / n_sub
            v_b = va + (vb - va) * frac + float(rng.uniform(-0.012, 0.012))
            wiggle = float(rng.uniform(-0.022, 0.022)) * np.sin(math.pi * u * float(rng.uniform(1.0, 2.0)) + float(rng.uniform(0, 6.28)))
            v_track = v_b + wiggle + edge_wave * (0.42 if abs_vc > 0.55 else 0.18)
            bw = float(rng.uniform(0.055, 0.102)) * (1.0 - 0.24 * (u ** 1.5))
            cross = np.clip((1.0 - np.abs(v - v_track) / (bw + 1e-5)) * 1.85, 0.0, 1.0)
            cross = cross * cross * (3.0 - 2.0 * cross)

            # Sample continuous contour with subtle per-bristle organic stagger (no blocky step edges!)
            u_s = np.clip(u_s_cont + float(rng.uniform(-0.025, 0.025)), 0.015, 0.36)
            u_e = np.clip(u_e_cont + float(rng.uniform(-0.035, 0.030)), 0.54, 0.990)
            t_b = np.clip((u - u_s) / np.maximum(u_e - u_s, 0.25), 0.0, 1.2)

            # Softly feathered organic gouache lead-in + dry-brush paper-tooth lift-off on trailing 35%!
            lead_dry = np.clip((0.20 - t_b) / 0.20, 0.0, 1.0)
            trail_dry = np.clip((t_b - 0.54) / 0.46, 0.0, 1.0)
            ink_rem = 1.15 - 0.98 * (trail_dry ** float(rng.uniform(1.35, 1.85))) - 0.28 * (lead_dry ** 1.4)
            dry_thresh = (0.12 + 0.52 * tooth) * (0.10 + 0.92 * trail_dry + 0.32 * lead_dry)
            deposit = np.clip((ink_rem - dry_thresh) * 3.6, 0.0, 1.0)
            lead_in = np.clip((u - u_s) / 0.068, 0.0, 1.0)
            trail_out = np.clip((u_e - u) / 0.072, 0.0, 1.0)
            lead_in = lead_in * lead_in * (3.0 - 2.0 * lead_in)
            trail_out = trail_out * trail_out * (3.0 - 2.0 * trail_out)

            sb = cross * deposit * lead_in * trail_out
            b_tone = 0.65 * clump_tone + 0.35 * float(rng.uniform(-0.9, 0.9))
            val_map = np.where(sb > canvas, b_tone, val_map)
            canvas = np.maximum(canvas, sb)

    # Loaded opaque gouache center mass (organically curved envelope so zero flat box or holes in cloud body!)
    u_env = np.maximum(0.0, np.sin(math.pi * np.clip((u - 0.04) / 0.80, 0.0, 1.0))) ** 0.58
    core_v = np.clip((0.78 * u_env - abs_v + (tooth - 0.5) * 0.11) / 0.16, 0.0, 1.0)
    core_u = np.clip((u - 0.09) / 0.09, 0.0, 1.0) * np.clip((0.70 - u + (tooth - 0.5) * 0.14) / 0.18, 0.0, 1.0)
    canvas = np.maximum(canvas, core_v * core_u * 0.96)
    val_map = val_map * 0.65 + (tooth_f - 0.5) * 0.45 - 0.14 * v
    return np.clip(canvas, 0.0, 1.0).astype(np.float32), np.clip(val_map, -1.0, 1.0).astype(np.float32)


def generate_ink_drop(S, rng):
    """Section 4.8, 7.1 & Revision 01 Item 12: Tactile solid moonlit-blue ink droplet at 256x256!
    Features authentic cold-press paper-tooth fiber absorption, uneven wet-ink density pooling
    (darker settled pigment ring + translucent marbled interior wash + fine pigment granulation).
    NEVER geometric circle, NEVER star-shaped, NEVER luminous halo!
    Returns (alpha [S,S], edge_darken [S,S], pigment_var [S,S]).
    """
    yy, xx = np.mgrid[-1.0:1.0:complex(S), -1.0:1.0:complex(S)].astype(np.float32)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    ca, sa = math.cos(ang), math.sin(ang)
    rx = xx * ca + yy * sa
    ry = -xx * sa + yy * ca
    aspect = float(rng.uniform(0.74, 1.32))
    rx *= aspect

    theta = np.arctan2(ry, rx)
    # Round S4f: Organic hand-dabbed gouache/watercolor blot matching static_05 (crisp painterly facets,
    # ZERO soft Gaussian cotton-balls, ZERO perfect circles, ZERO square ice-cubes, ZERO heart/clover notches!)
    p_exp = float(rng.uniform(2.15, 3.05))
    rad = np.power(np.power(np.abs(rx), p_exp) + np.power(np.abs(ry), p_exp) + 1e-8, 1.0 / p_exp)

    r_bound = np.full_like(theta, 0.56)
    for k, amp in [(1, 0.068), (2, 0.044), (3, 0.024), (4, 0.036), (5, 0.026)]:
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        r_bound += float(rng.uniform(0.38, 0.92)) * amp * np.cos(k * theta + ph)

    # Directional hog-bristle streak along brush axis + multi-scale cold-press paper grain
    tooth_coarse = _paper_tooth_2d(S, S, rng)
    tooth_fine = _paper_tooth_2d(S, S, rng)
    bristle_v = _smooth_1d_noise(S, 14.0, rng)[:, None]
    fib_x = _smooth_1d_noise(S, 28.0, rng)[None, :]
    paper_grain = 0.36 * tooth_coarse + 0.32 * tooth_fine + 0.20 * bristle_v + 0.12 * fib_x

    # Crisp chiseled flat-brush gouache edge with bristle dry-brush bite on trailing side (NEVER blurry!)
    trail_dry = np.clip((rx - 0.15) / 0.45, 0.0, 1.0)
    r_eff = rad + (paper_grain - 0.5) * (0.165 + 0.145 * trail_dry)
    alpha = np.clip((r_bound - r_eff) / 0.022, 0.0, 1.0)

    # Painterly watercolor ultramarine capillary drying rim + organic translucent marbled interior granulation!
    ph_p1 = float(rng.uniform(0.0, 6.28))
    ph_p2 = float(rng.uniform(0.0, 6.28))
    pool_bias = (
        0.78
        + 0.28 * np.cos(theta - ph_p1)
        + 0.16 * np.cos(3.0 * theta + ph_p2)
        + 0.34 * (0.5 - tooth_coarse)
    )
    # Sharp outer capillary pigment ring + subtle secondary inward bloom
    rim_outer = np.exp(-(((r_eff - (r_bound - 0.055)) / 0.078) ** 2))
    rim_inner = 0.38 * np.exp(-(((r_eff - (r_bound - 0.145)) / 0.095) ** 2))
    edge_ring = (rim_outer + rim_inner) * alpha * np.clip(pool_bias, 0.35, 1.35)
    edge_ring = np.clip(edge_ring * 0.88, 0.0, 0.94)
    r_norm = np.clip(r_eff / (r_bound + 1e-4), 0.0, 1.0)
    wash_swirl = _paper_tooth_2d(max(16, S // 2), max(16, S // 2), rng)
    wash_swirl = np.array(Image.fromarray((wash_swirl * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR), dtype=np.float32) / 255.0
    # Translucent marbled watercolor interior (lighter matte cobalt wash in center, cold-press granulation, deeper pooled rim)
    pigment_var = (
        0.14 * (1.0 - r_norm ** 1.45)
        + 0.62 * (wash_swirl - 0.5)
        + 0.76 * (paper_grain - 0.5)
        - 0.36 * edge_ring
    )

    # Occasional tiny crisp dry-brush paint fleck right beside dab edge
    n_splat = int(rng.choice([0, 0, 1]))
    for _ in range(n_splat):
        sa_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        s_dist = float(rng.uniform(0.64, 0.78))
        sx, sy = s_dist * math.cos(sa_ang), s_dist * math.sin(sa_ang)
        sr = float(rng.uniform(0.045, 0.085))
        sd = np.maximum(np.abs(xx - sx), np.abs(yy - sy))
        sa_m = np.clip((sr - sd + (paper_grain - 0.5) * 0.025) / 0.016, 0.0, 1.0)
        alpha = np.maximum(alpha, sa_m)
        edge_ring = np.maximum(edge_ring, sa_m * 0.60)

    return (
        np.clip(alpha, 0.0, 1.0).astype(np.float32),
        np.clip(edge_ring, 0.0, 1.0).astype(np.float32),
        np.clip(pigment_var, -1.0, 1.0).astype(np.float32),
    )


def generate_petal(S, rng):
    """Section 4.8, 7.1 & Revision 01 Item 12: Thin, delicate, subtly curved painted wildflower petal (256x256)!
    Returns (alpha [S,S], shade_var [S,S]) with graceful crescent curl, concave shadow crease,
    delicate veins, and tactile cold-press paper grain visible at 200% macro zoom (NEVER thick seed, NEVER glowing!).
    """
    yy, xx = np.mgrid[-1.0:1.0:complex(S), -1.0:1.0:complex(S)].astype(np.float32)
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    bend = sgn * float(rng.uniform(0.26, 0.42))
    y_c = yy - bend * (xx * xx - 0.28) - 0.06 * sgn * np.sin(xx * 2.4)
    t = np.clip((xx + 0.80) / 1.58, 0.0, 1.0)
    # Thinner delicate tapered wildflower petal silhouette (slender stem base, gentle rounded tip)
    half_w = 0.33 * (np.maximum(0.0, np.sin(math.pi * (t ** 0.78))) ** 0.88) + 0.016
    notch = 1.0 - 0.14 * np.exp(-((y_c / 0.085) ** 2)) * np.clip((t - 0.72) / 0.28, 0.0, 1.0)
    dist = np.abs(y_c) / (half_w * notch + 1e-5)

    tooth_c = _paper_tooth_2d(S, S, rng)
    tooth_f = _paper_tooth_2d(S, S, rng)
    paper = 0.52 * tooth_c + 0.48 * tooth_f

    in_u = np.clip((xx + 0.82) / 0.07, 0.0, 1.0) * np.clip((0.78 - xx) / 0.07, 0.0, 1.0)
    alpha = np.clip((1.0 - dist + (paper - 0.5) * 0.14) / 0.10, 0.0, 1.0) * in_u

    # Thin translucent petal surface shading: warm shaded base + clear curved-edge underside crease + soft veins + paper tooth!
    v_norm = y_c / (half_w + 0.06)
    vein = np.sin(v_norm * math.pi * 5.0) * np.clip(1.0 - dist, 0.0, 1.0) * 0.11
    curl_shade = -0.44 * ((1.0 - t) ** 1.5) + 0.38 * v_norm * sgn
    rim_curl = -0.26 * np.clip((dist - 0.68) / 0.32, 0.0, 1.0)
    shade_var = curl_shade + rim_curl + vein + 0.54 * (paper - 0.5)

    return np.clip(alpha, 0.0, 1.0).astype(np.float32), np.clip(shade_var, -1.0, 1.0).astype(np.float32)


def generate_flower_bloom_shaded(S, rng):
    """Track 1: Organically asymmetric painterly wildflower gouache dab cluster (eliminates symmetric 5-petal decals!).
    Returns (petal_a [S,S], core_a [S,S], petal_val [S,S] in [-1, 1]) with directional hog-bristle streaks,
    foreshortened overlapping petal dabs, concave petal cupping, and off-center warm pollen core.
    """
    yy, xx = np.mgrid[-1.0:1.0:complex(S), -1.0:1.0:complex(S)].astype(np.float32)
    petal_a = np.zeros((S, S), dtype=np.float32)
    petal_val = np.zeros((S, S), dtype=np.float32)
    rot0 = float(rng.uniform(0.0, 2.0 * math.pi))
    tooth_c = _paper_tooth_2d(S, S, rng)
    tooth_f = _paper_tooth_2d(S, S, rng)
    tooth = 0.55 * tooth_c + 0.45 * tooth_f
    bristle = _smooth_1d_noise(S, 14.0, rng)[:, None]

    # Asymmetric perspective tilt (mimics real meadow flowers viewed at natural 3/4 angles, never flat top-down stickers!)
    n_pet = int(rng.choice([3, 4, 5, 5, 6]))
    # Irregular angular spacing with one slightly wider natural gap
    raw_gaps = rng.uniform(0.72, 1.38, n_pet)
    raw_gaps /= float(np.sum(raw_gaps))
    angs = rot0 + np.cumsum(raw_gaps) * (2.0 * math.pi)
    # Sunlit direction in stamp space (upper-left)
    sun_x, sun_y = -0.65, -0.76

    for k in range(n_pet):
        ang = float(angs[k]) + float(rng.uniform(-0.18, 0.18))
        ca, sa = math.cos(ang), math.sin(ang)
        # Slight per-petal center offset so petals overlap organically like loose gouache brush dabs
        ox = float(rng.uniform(-0.07, 0.07))
        oy = float(rng.uniform(-0.07, 0.07))
        px = (xx - ox) * ca + (yy - oy) * sa
        py = -(xx - ox) * sa + (yy - oy) * ca
        # Subtle crescent bend along each petal dab
        bend = float(rng.uniform(-0.22, 0.22))
        py_c = py - bend * ((px - 0.34) ** 2)

        plen = float(rng.uniform(0.28, 0.50))
        pwid = float(rng.uniform(0.14, 0.28))
        center_r = float(rng.uniform(0.28, 0.42))
        # Tapered gouache dab (slightly fuller near outer tip, narrower at stem attachment)
        t_p = np.clip((px - (center_r - plen)) / (2.0 * plen + 1e-5), 0.0, 1.0)
        wid_mod = pwid * (0.68 + 0.48 * np.sin(math.pi * (t_p ** 0.72)))
        d = np.sqrt(((px - center_r) / plen) ** 2 + (py_c / np.maximum(wid_mod, 0.05)) ** 2)

        # Crisp painterly gouache edge with cold-press paper bite + bristle streak
        pa = np.clip((1.0 - d + (tooth - 0.5) * 0.28 + (bristle - 0.5) * 0.10) / 0.16, 0.0, 1.0)

        # Directional petal shading: sunlit side warmer/brighter, base & shaded petals cupped cooler
        sun_align = ca * sun_x + sa * sun_y
        cup_v = -0.35 * ((1.0 - t_p) ** 1.4) + 0.42 * sun_align + 0.38 * (tooth_f - 0.5) + float(rng.uniform(-0.16, 0.16))
        petal_val = np.where(pa > petal_a * 0.92, cup_v, petal_val)
        petal_a = np.maximum(petal_a, pa)

    # Off-center organic dabbed pollen core (never bullseye-centered circle!)
    cx_c = float(rng.uniform(-0.09, 0.09))
    cy_c = float(rng.uniform(-0.09, 0.09))
    c_asp = float(rng.uniform(0.78, 1.25))
    r_core = np.sqrt(((xx - cx_c) * c_asp) ** 2 + ((yy - cy_c) / c_asp) ** 2)
    core_a = np.clip((0.23 - r_core + (tooth - 0.5) * 0.10) / 0.085, 0.0, 1.0)
    return (
        np.clip(petal_a, 0.0, 1.0).astype(np.float32),
        np.clip(core_a, 0.0, 1.0).astype(np.float32),
        np.clip(petal_val, -1.0, 1.0).astype(np.float32),
    )


def generate_flower_bloom(S, rng):
    """Loose painterly wildflower gouache dab cluster (never crisp vector daisy stickers!)."""
    pa, ca, _ = generate_flower_bloom_shaded(S, rng)
    return pa, ca


def generate_broad_dry_drag(H, W, rng):
    """Item 1.3 + Rev02_001 Item 2: Short, WIDE, non-tapering organic hog-bristle dry-brush motion stroke!
    Width stays >= 70% of head width through tail (NEVER hairs/needles!), while the leading touch-down
    is organically chiseled & rounded with staggered bristle bundles (ZERO razor-straight 90-deg square box heads
    so fast camera dives NEVER form pixelated mosaic tiles or rectangular stairs!).
    """
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    tooth_c = _paper_tooth_2d(H, W, rng)
    tooth_f = _paper_tooth_2d(H, W, rng)
    tooth = 0.56 * tooth_c + 0.44 * tooth_f
    bristle = _smooth_1d_noise(H, 10.5, rng)[:, None]
    bristle_lo = _smooth_1d_noise(H, 4.5, rng)[:, None]
    edge_u = _smooth_1d_noise(W, 4.0, rng)[None, :]

    # Organic gently-rounded touch-down profile (v^2 curve + staggered bristle bundle offsets -> ZERO straight flat box!)
    chisel = float(rng.uniform(-0.09, 0.09))
    u_head_curve = 0.04 + 0.13 * (v * v) + chisel * v + (bristle_lo - 0.5) * 0.09 + (tooth_c - 0.5) * 0.06
    head_in = np.clip((u - u_head_curve) / 0.055, 0.0, 1.0)
    # Organic bristle-tip lift-off along trailing edge (stays >= 72% width!)
    u_tail_curve = 0.94 - 0.10 * (v * v) - chisel * 0.6 * v + (bristle_lo - 0.5) * 0.11
    tail_out = np.clip((u_tail_curve - u) / 0.08, 0.0, 1.0)

    # Broad painterly envelope: rounded organic front shoulders + >= 72% tail width + subtle edge wave
    tail_keep = float(rng.uniform(0.72, 0.84))
    front_round = np.sqrt(np.clip((u - 0.02) / 0.14, 0.12, 1.0))
    half_h = 0.86 * front_round * (1.0 - (1.0 - tail_keep) * np.clip((u - 0.36) / 0.64, 0.0, 1.0))
    edge_wob = (tooth_c - 0.5) * 0.18 + (bristle - 0.5) * 0.14 + (edge_u - 0.5) * 0.10
    v_mask = np.clip((half_h - np.abs(v) + edge_wob) / 0.11, 0.0, 1.0)

    # Loaded gouache front half -> crisp dry-brush paper-tooth fragmentation across full width!
    dry_t = np.clip((u - 0.36) / 0.60, 0.0, 1.0)
    ink_load = 1.06 - 0.82 * (dry_t ** 1.12)
    paper_thresh = (0.16 + 0.78 * dry_t) * (0.58 * tooth + 0.42 * bristle)
    dry_skip = np.clip((ink_load - paper_thresh) * 5.6, 0.0, 1.0)

    alpha = v_mask * head_in * tail_out * dry_skip
    val_map = ((bristle - 0.5) * 0.62 + (tooth_f - 0.5) * 0.45) * 1.4
    return np.clip(alpha, 0.0, 1.0).astype(np.float32), np.clip(val_map, -1.0, 1.0).astype(np.float32)


def generate_ink_streak(H, W, rng):
    """Round S4c: Matte organic watercolor ink blot with short full-width cold-press paper-tooth tail!
    Matches anti_02_hair_thin_tail.png RIGHT SIDE (zero Pac-Man ghost legs, zero cartoon outline ring!).
    Returns (alpha [H,W], edge_ring [H,W], pigment_var [H,W]).
    """
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    tooth_c = _paper_tooth_2d(H, W, rng)
    tooth_f = _paper_tooth_2d(H, W, rng)
    paper = 0.52 * tooth_c + 0.48 * tooth_f
    swirl = _paper_tooth_2d(max(12, H // 2), max(24, W // 2), rng)
    swirl = np.array(Image.fromarray((swirl * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0

    du_h = (u - 0.30) / 0.24
    dv_h = v / 0.68
    r_head = np.sqrt(du_h * du_h + dv_h * dv_h)
    ang_h = np.arctan2(dv_h, du_h)
    wob_h = (
        0.055 * np.cos(2.0 * ang_h + float(rng.uniform(0, 6.28)))
        + 0.026 * np.sin(3.0 * ang_h + float(rng.uniform(0, 6.28)))
        + 0.024 * np.cos(4.0 * ang_h + float(rng.uniform(0, 6.28)))
    )
    r_h_eff = r_head + (paper - 0.5) * 0.12 - wob_h
    head_a = np.clip((0.92 - r_h_eff) / 0.075, 0.0, 1.0)
    front_arc = np.clip((0.56 - u) / 0.18, 0.0, 1.0)
    head_edge = np.clip(np.exp(-(((r_h_eff - 0.78) / 0.20) ** 2)) * head_a * front_arc * 0.54, 0.0, 0.62)

    tail_t = np.clip((u - 0.36) / 0.52, 0.0, 1.0)
    half_w_t = 0.66 * (1.0 - 0.18 * tail_t) + 0.05 * np.sin(u * 14.0 + float(rng.uniform(0, 6.28)))
    v_tail = np.clip((half_w_t - np.abs(v) + (paper - 0.5) * 0.18) / 0.09, 0.0, 1.0)
    in_tail = np.clip((u - 0.30) / 0.08, 0.0, 1.0) * np.clip((0.90 - u) / 0.08, 0.0, 1.0)
    ink_rem = 1.02 - 1.12 * (tail_t ** 1.18)
    tooth_cut = (0.16 + 0.78 * tail_t) * (0.64 * tooth_f + 0.36 * tooth_c)
    dry_grain = np.clip((ink_rem - tooth_cut) * 4.8, 0.0, 1.0)
    tail_a = v_tail * in_tail * dry_grain * 0.88

    alpha = np.maximum(head_a, tail_a)
    tail_rim = tail_a * np.clip((np.abs(v) / (half_w_t + 1e-4) - 0.68) / 0.24, 0.0, 1.0) * 0.38
    edge_ring = np.maximum(head_edge, tail_rim)
    pigment_var = 0.52 * (swirl - 0.5) + 0.50 * (paper - 0.5) - 0.20 * edge_ring
    return (
        np.clip(alpha, 0.0, 1.0).astype(np.float32),
        np.clip(edge_ring, 0.0, 1.0).astype(np.float32),
        np.clip(pigment_var, -1.0, 1.0).astype(np.float32),
    )


def build_or_load_brush_library(force_rebuild=False):
    """Build or load cached high-res Strassmann hairy brush library (.npz, Rev02 wide-tail tactile upgrade)."""
    os.makedirs(BRUSH_CACHE, exist_ok=True)
    lib_path = os.path.join(BRUSH_CACHE, "brush_library.npz")
    if os.path.exists(lib_path) and not force_rebuild:
        data = np.load(lib_path)
        if all(k in data.files for k in ("cloud", "ink_var", "petal_var", "broad_drag", "ink_streak_alpha", "flower_val")):
            return {k: data[k] for k in data.files}

    rng = np.random.default_rng(19860819)
    n_var = 10

    sw_a, sw_v = zip(*[generate_hairy_ribbon(80, 224, rng, "sweep") for _ in range(n_var)])
    fl_a, fl_v = zip(*[generate_hairy_ribbon(144, 352, rng, "flat") for _ in range(n_var)])
    cl_a, cl_v = zip(*[generate_cloud_brush(144, 352, rng) for _ in range(n_var)])
    dr_a, dr_v = zip(*[generate_hairy_ribbon(72, 288, rng, "drag_strands") for _ in range(n_var)])
    bd_a, bd_v = zip(*[generate_broad_dry_drag(96, 224, rng) for _ in range(n_var)])

    ink_a, ink_e, ink_v = zip(*[generate_ink_drop(256, rng) for _ in range(n_var)])
    is_a, is_e, is_v = zip(*[generate_ink_streak(128, 256, rng) for _ in range(n_var)])
    pet_a, pet_v = zip(*[generate_petal(256, rng) for _ in range(n_var)])
    flw_p, flw_c, flw_v = zip(*[generate_flower_bloom_shaded(128, rng) for _ in range(8)])

    lib = {
        "sweep": np.stack(sw_a, axis=0),
        "sweep_val": np.stack(sw_v, axis=0),
        "flat": np.stack(fl_a, axis=0),
        "flat_val": np.stack(fl_v, axis=0),
        "cloud": np.stack(cl_a, axis=0),
        "cloud_val": np.stack(cl_v, axis=0),
        "drag_strands": np.stack(dr_a, axis=0),
        "drag_val": np.stack(dr_v, axis=0),
        "broad_drag": np.stack(bd_a, axis=0),
        "broad_drag_val": np.stack(bd_v, axis=0),
        "ink_alpha": np.stack(ink_a, axis=0),
        "ink_edge": np.stack(ink_e, axis=0),
        "ink_var": np.stack(ink_v, axis=0),
        "ink_streak_alpha": np.stack(is_a, axis=0),
        "ink_streak_edge": np.stack(is_e, axis=0),
        "ink_streak_var": np.stack(is_v, axis=0),
        "petal": np.stack(pet_a, axis=0),
        "petal_var": np.stack(pet_v, axis=0),
        "flower_petal": np.stack(flw_p, axis=0),
        "flower_core": np.stack(flw_c, axis=0),
        "flower_val": np.stack(flw_v, axis=0),
    }
    np.savez_compressed(lib_path, **lib)
    save_contact_sheet(lib, os.path.join(BRUSH_CACHE, "brush_contact_sheet.png"))
    print(f"Built Rev02 wide-tail tactile Strassmann brush library -> {lib_path}")
    return lib


def save_contact_sheet(lib, out_png):
    """Render visual contact sheet of all 5 brush families on warm paper (#EFEBE1) for direct visual QA."""
    bg = np.array([239, 235, 225], dtype=np.float32)  # Paper #EFEBE1
    W, H = 1200, 740
    img = np.broadcast_to(bg, (H, W, 3)).copy()

    def blit(mask, x0, y0, tw, th, col_rgb):
        m = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
        col = np.array(col_rgb, dtype=np.float32)
        patch = img[y0:y0+th, x0:x0+tw]
        img[y0:y0+th, x0:x0+tw] = patch * (1.0 - m[..., None]) + col * m[..., None]

    # Row 1: 6 sweep brushes (grass green)
    for i in range(6):
        blit(lib["sweep"][i], 20 + i * 192, 20, 180, 62, [95, 120, 56])
    # Row 2: 5 flat brushes (sky blue)
    for i in range(5):
        blit(lib["flat"][i], 20 + i * 232, 110, 220, 84, [94, 143, 203])
    # Row 3: 5 drag_strands (motion yellow-green)
    for i in range(5):
        blit(lib["drag_strands"][i], 20 + i * 232, 225, 220, 68, [156, 174, 76])
    # Row 4: 8 ink_drops (moonlit blue with darker edge!)
    for i in range(8):
        a = lib["ink_alpha"][i]
        e = lib["ink_edge"][i]
        m = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
        em = np.array(Image.fromarray((e * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
        col = np.array([36, 57, 122], dtype=np.float32) * (1.0 - 0.35 * em[..., None])
        x0, y0 = 25 + i * 142, 330
        patch = img[y0:y0+96, x0:x0+96]
        img[y0:y0+96, x0:x0+96] = patch * (1.0 - m[..., None]) + col * m[..., None]
    # Row 5: 6 petals + 4 blooms on dark sage card so white reads clearly!
    img[460:710, 15:1185] = np.array([95, 120, 56], dtype=np.float32)
    for i in range(6):
        blit(lib["petal"][i], 30 + i * 115, 480, 96, 96, [241, 238, 228])
    for i in range(4):
        blit(lib["flower_petal"][i], 730 + i * 110, 480, 96, 96, [241, 238, 228])
        blit(lib["flower_core"][i], 730 + i * 110, 480, 96, 96, [230, 217, 168])
    # Extra row: 5 more sweep/drag variants on sage
    for i in range(5):
        blit(lib["drag_strands"][i + 5], 30 + i * 226, 610, 210, 68, [201, 212, 106])

    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out_png)


if __name__ == "__main__":
    build_or_load_brush_library(force_rebuild=True)
