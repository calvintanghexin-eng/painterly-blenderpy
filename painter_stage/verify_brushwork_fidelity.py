"""Track 1 Visual Verification & Self-Review Harness (100% standalone — no Blender or .npz cache required).

Renders deterministic Before (legacy baseline, enable_tactile_paint=False) vs After (Track 1 tactile gouache,
enable_tactile_paint=True) side-by-side comparison PNGs with 200% macro zoom crops under:
    comparisons/track1_brushwork/

Verifies every rendered frame passes palette.check_forbidden_colors() with ok == True (color_warnings == 0).
"""
import os
import sys
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.environ.get("PAINTERLY_ROOT") or str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))

import palette as pal
import brushes as br
import stroke_engine as se
import yuasa_opening as yo
import yuasa_rolling_sky as yrs
import upward_grass_and_props as ugp

OUT_DIR = os.path.join(ROOT, "comparisons", "track1_brushwork")

LEGACY_PARAMS = dict(se.DEFAULT_PARAMS, enable_tactile_paint=False)
UPGRADED_PARAMS = dict(se.DEFAULT_PARAMS, enable_tactile_paint=True)


def _legacy_symmetric_flower_brushes(S=128):
    """Build legacy symmetric 5-petal flower stamps for apples-to-apples Before-vs-After stress test."""
    rng = np.random.default_rng(19860819)
    yy, xx = np.mgrid[-1.0:1.0:complex(S), -1.0:1.0:complex(S)].astype(np.float32)
    fl_p, fl_c = [], []
    for _ in range(8):
        petal_a = np.zeros((S, S), dtype=np.float32)
        rot0 = float(rng.uniform(0.0, 2.0 * math.pi))
        tooth = br._paper_tooth_2d(S, S, rng)
        n_pet = 5
        for k in range(n_pet):
            ang = rot0 + k * (2.0 * math.pi / n_pet) + float(rng.uniform(-0.18, 0.18))
            ca, sa = math.cos(ang), math.sin(ang)
            px = xx * ca + yy * sa
            py = -xx * sa + yy * ca
            d = np.sqrt(((px - 0.36) / 0.40) ** 2 + (py / 0.24) ** 2)
            pa = np.clip((1.0 - d + (tooth - 0.5) * 0.20) / 0.24, 0.0, 1.0)
            petal_a = np.maximum(petal_a, pa)
        r_core = np.sqrt(xx * xx + yy * yy)
        core_a = np.clip((0.24 - r_core + (tooth - 0.5) * 0.08) / 0.10, 0.0, 1.0)
        fl_p.append(np.clip(petal_a, 0.0, 1.0).astype(np.float32))
        fl_c.append(np.clip(core_a, 0.0, 1.0).astype(np.float32))
    return np.stack(fl_p, axis=0), np.stack(fl_c, axis=0)


def _finish_frame(canvas, params, frame_idx=0, b_state=0):
    """Run shared Pass D finishing & forbidden-color audit without writing intermediate PNG."""
    H, W, _ = canvas.shape
    return se._finish_and_save_canvas(canvas.copy(), H, W, b_state, params, False, frame_idx, out_png=None)


def _crop_200(img_u8, cx_frac, cy_frac, out_w, out_h):
    """Extract a 200% nearest-neighbor macro zoom crop (each source pixel becomes a crisp 2x2 block)."""
    H, W, _ = img_u8.shape
    src_w = max(16, out_w // 2)
    src_h = max(16, out_h // 2)
    x0 = int(np.clip(round(cx_frac * W - src_w * 0.5), 0, max(0, W - src_w)))
    y0 = int(np.clip(round(cy_frac * H - src_h * 0.5), 0, max(0, H - src_h)))
    patch = img_u8[y0:y0 + src_h, x0:x0 + src_w]
    return np.array(Image.fromarray(patch).resize((out_w, out_h), Image.NEAREST))


def _compose_sbs_with_macros(before_u8, after_u8, title, macro_specs, out_png):
    """Compose a clean side-by-side Before vs After comparison sheet with 200% macro crop strips below."""
    H, W, _ = before_u8.shape
    disp_w, disp_h = 640, int(round(640 * H / float(W)))
    b_disp = np.array(Image.fromarray(before_u8).resize((disp_w, disp_h), Image.LANCZOS))
    a_disp = np.array(Image.fromarray(after_u8).resize((disp_w, disp_h), Image.LANCZOS))

    pad = 12
    header_h = 34
    sub_h = 24
    n_mac = len(macro_specs)
    mac_w = 308
    mac_h = 200
    total_w = pad * 3 + disp_w * 2
    total_h = header_h + sub_h + disp_h + pad * 2 + (sub_h + mac_h + pad if n_mac > 0 else 0)

    sheet = Image.new("RGB", (total_w, total_h), (239, 235, 225))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, total_w, header_h], fill=(36, 57, 122))
    draw.text((pad, 10), title, fill=(241, 238, 228))

    y_top = header_h + pad // 2
    draw.text((pad, y_top), "BEFORE (Legacy Baseline: enable_tactile_paint=False)", fill=(52, 62, 78))
    draw.text((pad * 2 + disp_w, y_top), "AFTER (Track 1 Tactile Gouache: enable_tactile_paint=True)", fill=(36, 57, 122))

    y_img = y_top + sub_h
    sheet.paste(Image.fromarray(b_disp), (pad, y_img))
    sheet.paste(Image.fromarray(a_disp), (pad * 2 + disp_w, y_img))

    # Draw subtle crop indicator boxes on top images
    for label, cx_f, cy_f in macro_specs:
        bw = (mac_w // 2) * (disp_w / float(W))
        bh = (mac_h // 2) * (disp_h / float(H))
        for ox in (pad, pad * 2 + disp_w):
            rx0 = ox + cx_f * disp_w - 0.5 * bw
            ry0 = y_img + cy_f * disp_h - 0.5 * bh
            draw.rectangle([rx0, ry0, rx0 + bw, ry0 + bh], outline=(244, 230, 190), width=2)

    if n_mac > 0:
        y_m_lbl = y_img + disp_h + pad
        y_m_img = y_m_lbl + sub_h
        # Place macro pairs cleanly across bottom strip (up to 2 pairs = 4 macro tiles)
        x_cur = pad
        for label, cx_f, cy_f in macro_specs[:2]:
            mb = _crop_200(before_u8, cx_f, cy_f, mac_w, mac_h)
            ma = _crop_200(after_u8, cx_f, cy_f, mac_w, mac_h)
            draw.text((x_cur, y_m_lbl), f"200% BEFORE: {label}", fill=(52, 62, 78))
            sheet.paste(Image.fromarray(mb), (x_cur, y_m_img))
            x_cur += mac_w + pad
            draw.text((x_cur, y_m_lbl), f"200% AFTER: {label}", fill=(36, 57, 122))
            sheet.paste(Image.fromarray(ma), (x_cur, y_m_img))
            x_cur += mac_w + pad

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    sheet.save(out_png)


def render_stress_test_plate(W, H, brush_lib, params, use_legacy_flowers=False):
    """Dedicated 4-quadrant brush & palette stress-test plate:
      TL: Overlapping flat/cloud sky & cumulus gouache strokes (wet-on-wet + impasto ridges + capillary rims)
      TR: Dry-brush grass sweep strokes over warm cold-press paper (canvas-anchored tooth + warm/cool tips)
      BL: Wildflower meadow cluster grounded into grass strokes (organic asymmetric blooms vs symmetric decals)
      BR: White-Night DeepestBlue sky with matte cobalt watercolor ink drops & streaks
    """
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    hw_mid, hh_mid = W // 2, H // 2
    sky1 = pal.get_sky(1)
    sky5 = pal.get_sky(5)

    # Quadrant backgrounds
    # TL: Sky 1 gradient
    yt = np.linspace(0.0, 1.0, hh_mid, dtype=np.float32)[:, None, None]
    canvas[:hh_mid, :hw_mid] = sky1["zenith"][None, None, :] * (1.0 - yt) + sky1["horizon"][None, None, :] * yt
    # TR: Warm cold-press paper card
    canvas[:hh_mid, hw_mid:] = pal.PAPER_COLOR[None, None, :]
    # BL: Meadow olive base
    canvas[hh_mid:, :hw_mid] = (pal.GRASS_DARK * 0.45 + pal.GRASS_MID * 0.55)[None, None, :]
    # BR: DeepestBlue White-Night sky
    yb = np.linspace(0.0, 1.0, H - hh_mid, dtype=np.float32)[:, None, None]
    canvas[hh_mid:, hw_mid:] = sky5["zenith"][None, None, :] * (1.0 - yb) + sky5["horizon"][None, None, :] * yb

    flat_b, flat_v = brush_lib["flat"], brush_lib["flat_val"]
    cloud_b, cloud_v = brush_lib["cloud"], brush_lib["cloud_val"]
    sweep_b, sweep_v = brush_lib["sweep"], brush_lib["sweep_val"]
    ink_a, ink_e, ink_v = brush_lib["ink_alpha"], brush_lib["ink_edge"], brush_lib["ink_var"]
    is_a, is_e, is_v = brush_lib["ink_streak_alpha"], brush_lib["ink_streak_edge"], brush_lib["ink_streak_var"]

    flw_lib = brush_lib
    if use_legacy_flowers:
        lp, lc = _legacy_symmetric_flower_brushes(128)
        flw_lib = dict(brush_lib, flower_petal=lp, flower_core=lc)

    with se.paint_physics_context(params=params, paper_state=0):
        # TL: Diagonal sky washes + sculpted cumulus cloud (cool underside -> warm cream crown)
        rng = np.random.default_rng(4201)
        for i in range(14):
            x0 = float(rng.uniform(20, hw_mid - 200))
            y0 = float(rng.uniform(30, hh_mid - 40))
            col = sky1["mid_sky"] if i % 2 == 0 else sky1["zenith"] * 0.6 + sky1["mid_sky"] * 0.4
            se.draw_curved_stroke(
                canvas, x0, y0, x0 + 210, y0 - 42, float(rng.uniform(-14, 14)), 36.0,
                flat_b[i % len(flat_b)], col, None, 0.68,
                val_mod_tex=flat_v[i % len(flat_v)], val_strength=0.10,
            )
        # Cloud shadow base & sunlit domes
        for i in range(6):
            cx = 160.0 + i * 52.0
            se.draw_curved_stroke(
                canvas, cx - 95, 215, cx + 95, 198, 12.0, 34.0,
                cloud_b[i % len(cloud_b)], sky1["cloud_dark"], None, 0.94,
                val_mod_tex=cloud_v[i % len(cloud_v)], val_strength=0.08, capillary_rim=0.0,
            )
        for i in range(10):
            cx = 140.0 + i * 38.0
            cy = 175.0 - 28.0 * math.sin(math.pi * i / 9.0)
            se.draw_curved_stroke(
                canvas, cx - 82, cy, cx + 82, cy - 16, -14.0, 32.0,
                cloud_b[(i + 2) % len(cloud_b)], sky1["cloud_light"], None, 0.95,
                val_mod_tex=cloud_v[(i + 2) % len(cloud_v)], val_strength=0.08, capillary_rim=0.0,
            )

        # TR: Dry-brush grass sweeps over cold-press paper (shows canvas-anchored tooth across overlapping strokes!)
        for i in range(18):
            x0 = hw_mid + 45.0 + (i % 6) * 86.0
            y0 = hh_mid - 32.0 - (i // 6) * 58.0
            c0 = pal.GRASS_DARK if i % 3 == 0 else pal.GRASS_MID
            c1 = pal.GRASS_BRIGHT if i % 2 == 0 else pal.GRASS_MID
            se.draw_curved_stroke(
                canvas, x0, y0, x0 + 135.0, y0 - 110.0, -24.0 + (i % 3) * 8.0, 20.0 + (i % 4) * 4.0,
                sweep_b[i % len(sweep_b)], c0, c1, 0.92,
                val_mod_tex=sweep_v[i % len(sweep_v)], val_strength=0.11,
            )

        # BL: Rich grass sweeps + grounded wildflower cluster
        for i in range(28):
            x0 = float(rng.uniform(20, hw_mid - 40))
            y0 = float(rng.uniform(hh_mid + 70, H - 15))
            c0 = pal.GRASS_DARK if i % 2 == 0 else pal.GRASS_MID
            c1 = pal.GRASS_MID if i % 2 == 0 else pal.GRASS_BRIGHT
            se.draw_curved_stroke(
                canvas, x0, y0, x0 + float(rng.uniform(70, 140)), y0 - float(rng.uniform(55, 115)),
                float(rng.uniform(-22, 18)), float(rng.uniform(14, 24)),
                sweep_b[i % len(sweep_b)], c0, c1, 0.92,
                val_mod_tex=sweep_v[i % len(sweep_v)], val_strength=0.09,
            )
        flw_coords = [
            (130, hh_mid + 125, 22), (195, hh_mid + 165, 26), (265, hh_mid + 115, 19),
            (325, hh_mid + 185, 28), (395, hh_mid + 140, 23), (470, hh_mid + 195, 25),
            (235, hh_mid + 245, 24), (360, hh_mid + 265, 21), (510, hh_mid + 125, 20),
        ]
        flw_sh = (pal.GRASS_DARK * 0.72 + pal.MOON_BLUE * 0.20).astype(np.float32)
        for fi, (fx, fy, fr) in enumerate(flw_coords):
            se.draw_painterly_wildflower(
                canvas, float(fx), float(fy), float(fr), float(fr) * 0.80,
                0.45 * fi, flw_lib, fi, pal.FLOWER_WHITE, pal.FLOWER_CORE,
                alpha_scale=0.95, col_shadow=flw_sh,
            )

        # BR: White-Night DeepestBlue sky with matte cobalt watercolor ink drops & streaks
        for i in range(6):
            ix = hw_mid + 100.0 + (i % 3) * 165.0
            iy = hh_mid + 105.0 + (i // 3) * 145.0
            se.draw_stamp(
                canvas, ix, iy, 38.0 + (i % 2) * 10.0, 32.0 + (i % 3) * 6.0, 0.5 * i,
                ink_a[i % len(ink_a)], pal.INK_NIGHT_CORE,
                edge_tex=ink_e[i % len(ink_e)], col_edge=pal.INK_NIGHT_RIM,
                alpha_scale=0.94, val_tex=ink_v[i % len(ink_v)], val_strength=0.14,
            )
        for i in range(3):
            sx = hw_mid + 175.0 + i * 145.0
            sy = hh_mid + 175.0 + (i - 1) * 42.0
            se.draw_stamp(
                canvas, sx, sy, 52.0, 26.0, -0.35 + 0.15 * i,
                is_a[i % len(is_a)], pal.INK_NIGHT_CORE,
                edge_tex=is_e[i % len(is_e)], col_edge=pal.INK_NIGHT_RIM,
                alpha_scale=0.90, val_tex=is_v[i % len(is_v)], val_strength=0.14,
            )

    # Clean warm paper divider cross between quadrants
    canvas[hh_mid - 2:hh_mid + 2, :] = pal.PAPER_COLOR
    canvas[:, hw_mid - 2:hw_mid + 2] = pal.PAPER_COLOR
    return _finish_frame(canvas, params, frame_idx=0, b_state=0)


def render_upward_and_night_combo(W, H, brush_lib, params):
    """Left half: Sky 1 sunlit upward_framing_grass; Right half: Sky 5 White-Night grass + cobalt ink floaters."""
    sky1 = pal.get_sky(1)
    sky5 = pal.get_sky(5)
    hw = W // 2

    # Render full Sky 1 & Sky 5 canvases then split left/right for clean dual-mood verification
    c1 = np.zeros((H, W, 3), dtype=np.float32)
    yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    c1[:] = sky1["zenith"][None, None, :] * (1.0 - yt) + sky1["horizon"][None, None, :] * yt

    c5 = np.zeros((H, W, 3), dtype=np.float32)
    c5[:] = sky5["zenith"][None, None, :] * (1.0 - yt) + sky5["horizon"][None, None, :] * yt

    with se.paint_physics_context(params=params, paper_state=0):
        ugp.draw_upward_framing_grass(
            c1, W, H, sky1, brush_lib, frame_idx=12, shot="F5",
            sample_bilinear_fn=se._sample_bilinear,
        )
        ugp.draw_upward_framing_grass(
            c5, W, H, sky5, brush_lib, frame_idx=18, shot="F5",
            sample_bilinear_fn=se._sample_bilinear, shallow_rim=True,
        )
        # Paint floating cobalt ink droplets in Sky 5 upper-right sky opening
        ink_a, ink_e, ink_v = brush_lib["ink_alpha"], brush_lib["ink_edge"], brush_lib["ink_var"]
        drops = [(0.62, 0.24, 24), (0.71, 0.34, 34), (0.82, 0.22, 18), (0.76, 0.48, 28), (0.88, 0.38, 22), (0.65, 0.44, 16)]
        for i, (xf, yf, rad) in enumerate(drops):
            se.draw_stamp(
                c5, xf * W, yf * H, float(rad), float(rad) * 0.86, 0.6 * i,
                ink_a[i % len(ink_a)], pal.INK_NIGHT_CORE,
                edge_tex=ink_e[i % len(ink_e)], col_edge=pal.INK_NIGHT_RIM,
                alpha_scale=0.92, val_tex=ink_v[i % len(ink_v)], val_strength=0.14,
            )

    combo = np.concatenate([c1[:, :hw], c5[:, hw:]], axis=1)
    combo[:, hw - 2:hw + 2] = pal.PAPER_COLOR
    return _finish_frame(combo, params, frame_idx=18, b_state=0)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    brush_lib = br.build_or_load_brush_library(force_rebuild=False)
    W, H = 1280, 720
    sky1 = pal.get_sky(1)
    audits = {}

    def record(name, audit):
        audits[name] = audit
        status = "PASS" if audit["ok"] else "FAIL"
        print(
            f"[{status}] {name:42s} | pink={audit['pink_magenta_pct']:.4f}% "
            f"cyan={audit['cyan_teal_pct']:.4f}% blk={audit['pure_black_pct']:.4f}% "
            f"wht={audit['pure_white_pct']:.4f}%"
        )

    # 1) Brush & Palette Stress-Test Plate
    b_st, a_b_st = render_stress_test_plate(W, H, brush_lib, LEGACY_PARAMS, use_legacy_flowers=True)
    a_st, a_a_st = render_stress_test_plate(W, H, brush_lib, UPGRADED_PARAMS, use_legacy_flowers=False)
    record("01_stress_test_before", a_b_st)
    record("01_stress_test_after", a_a_st)
    _compose_sbs_with_macros(
        b_st, a_st,
        "Track 1 Verification 01 - Brushwork, Paper Tooth, Impasto, Wildflowers & Night Ink",
        [("Wildflowers & Grass Grounding", 0.25, 0.74), ("Dry-Brush Tooth & Impasto", 0.72, 0.28)],
        os.path.join(OUT_DIR, "01_brush_palette_stress_test.png"),
    )

    # 2) Pure-2D Shot 05-01a (f24=14)
    with se.paint_physics_context(params=LEGACY_PARAMS, paper_state=1):
        c_b_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 14, se.draw_curved_stroke, se.draw_stamp)
    b_1a, a_b_1a = _finish_frame(c_b_1a, LEGACY_PARAMS, frame_idx=7, b_state=1)
    with se.paint_physics_context(params=UPGRADED_PARAMS, paper_state=1):
        c_a_1a = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01a", 14, se.draw_curved_stroke, se.draw_stamp)
    a_1a, a_a_1a = _finish_frame(c_a_1a, UPGRADED_PARAMS, frame_idx=7, b_state=1)
    record("02_shot_05_01a_before", a_b_1a)
    record("02_shot_05_01a_after", a_a_1a)
    _compose_sbs_with_macros(
        b_1a, a_1a,
        "Track 1 Verification 02 - Pure-2D Shot 05-01a (f24=14: Diagonal Sky, Cumulus & Surging Grass)",
        [("Cumulus Underside & Sky Tooth", 0.44, 0.21), ("Surging Grass Tips", 0.42, 0.68)],
        os.path.join(OUT_DIR, "02_shot_05_01a_comparison.png"),
    )

    # 3) Pure-2D Shot 05-01b (f24=44)
    with se.paint_physics_context(params=LEGACY_PARAMS, paper_state=1):
        c_b_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp)
    b_1b, a_b_1b = _finish_frame(c_b_1b, LEGACY_PARAMS, frame_idx=22, b_state=1)
    with se.paint_physics_context(params=UPGRADED_PARAMS, paper_state=1):
        c_a_1b = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, "05-01b", 44, se.draw_curved_stroke, se.draw_stamp)
    a_1b, a_a_1b = _finish_frame(c_a_1b, UPGRADED_PARAMS, frame_idx=22, b_state=1)
    record("03_shot_05_01b_before", a_b_1b)
    record("03_shot_05_01b_after", a_a_1b)
    _compose_sbs_with_macros(
        b_1b, a_1b,
        "Track 1 Verification 03 - Pure-2D Shot 05-01b (f24=44: Meadow Skim & Cloud-Shadow Wave)",
        [("Meadow Perspective Brushwork", 0.38, 0.72), ("Cumulus & Far Ridge", 0.66, 0.28)],
        os.path.join(OUT_DIR, "03_shot_05_01b_comparison.png"),
    )

    # 4) Pure-2D Shot 05-02 (f24=98)
    with se.paint_physics_context(params=LEGACY_PARAMS, paper_state=1):
        c_b_02 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 98, se.draw_curved_stroke, se._sample_bilinear)
    b_02, a_b_02 = _finish_frame(c_b_02, LEGACY_PARAMS, frame_idx=49, b_state=1)
    with se.paint_physics_context(params=UPGRADED_PARAMS, paper_state=1):
        c_a_02 = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, 98, se.draw_curved_stroke, se._sample_bilinear)
    a_02, a_a_02 = _finish_frame(c_a_02, UPGRADED_PARAMS, frame_idx=49, b_state=1)
    record("04_shot_05_02_before", a_b_02)
    record("04_shot_05_02_after", a_a_02)
    _compose_sbs_with_macros(
        b_02, a_02,
        "Track 1 Verification 04 - Pure-2D Shot 05-02 (f24=98: Rolling Sky & Backlit Curved Grass)",
        [("Billowy Cloud Domes & Trails", 0.54, 0.42), ("Backlit Meadow Rim Grass", 0.18, 0.76)],
        os.path.join(OUT_DIR, "04_shot_05_02_comparison.png"),
    )

    # 5) Upward Framing Grass (Sky 1) + White-Night DeepestBlue Ink Drops (Sky 5)
    b_up, a_b_up = render_upward_and_night_combo(W, H, brush_lib, LEGACY_PARAMS)
    a_up, a_a_up = render_upward_and_night_combo(W, H, brush_lib, UPGRADED_PARAMS)
    record("05_upward_grass_night_before", a_b_up)
    record("05_upward_grass_night_after", a_a_up)
    _compose_sbs_with_macros(
        b_up, a_up,
        "Track 1 Verification 05 - Upward Backlit Grass (Sky 1) & White-Night Ink Drops (Sky 5)",
        [("Sunlit Grass-Tip Translucency", 0.22, 0.68), ("Night Ink Capillary Rim", 0.73, 0.36)],
        os.path.join(OUT_DIR, "05_upward_grass_and_night_ink_comparison.png"),
    )

    # Save JSON audit report
    color_warnings = sum(0 if v["ok"] else 1 for v in audits.values())
    summary = {
        "color_warnings": color_warnings,
        "all_ok": color_warnings == 0,
        "frames_audited": len(audits),
        "audits": audits,
    }
    audit_json = os.path.join(OUT_DIR, "audit_summary.json")
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved 5 comparison PNGs + audit_summary.json -> {OUT_DIR}")
    print(f"Total frames audited: {len(audits)} | color_warnings: {color_warnings}")
    if color_warnings > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
