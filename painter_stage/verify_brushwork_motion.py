"""Track 1 Round 3 Motion Verification & Temporal Stability Audit Harness (100% standalone — no Blender or .npz cache required).

Renders side-by-side animated Before (legacy baseline, enable_tactile_paint=False) vs After (Track 1 tactile gouache,
enable_tactile_paint=True) comparisons at 24fps (matching the production on-2s drawing cadence) for the 3 key pure-2D
dynamic sequences:
  1. 05-01a + 05-01b Continuous Opening Sequence (f24=0..65, 66 frames / 2.75s @ 24fps, 33 unique drawings)
  2. 05-02 Rolling Sky + Backlit Curved Grass (f24=88..131, 44 frames / 1.83s @ 24fps, 22 unique drawings)
  3. Upward Backlit Grass (Sky 1, 24f) + White-Night Cobalt Ink Drops (Sky 5, 24f) (48 frames / 2.00s @ 24fps, 24 drawings)

Exports under comparisons/track1_brushwork/:
  - 24fps web-playable H.264 MP4s (yuv420p, +faststart) via PyAV
  - 12fps inline-playable animated GIFs (~960px wide side-by-side)
  - 6-drawing consecutive contact strips + 5x amplified frame-to-frame diff PNGs
  - temporal_audit.json with 100% frame forbidden-color audit + Before-vs-After temporal flicker metrics
"""
import os
import sys
import json
import math
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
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

# Worker-local brush library cache
_WORKER_BRUSHES = None


def _get_worker_brushes():
    global _WORKER_BRUSHES
    if _WORKER_BRUSHES is None:
        _WORKER_BRUSHES = br.build_or_load_brush_library(force_rebuild=False)
    return _WORKER_BRUSHES


def _finish_frame(canvas, params, frame_idx, b_state):
    H, W, _ = canvas.shape
    return se._finish_and_save_canvas(canvas.copy(), H, W, b_state, params, False, frame_idx, out_png=None)


def _render_sky1_upward_grass(W, H, brush_lib, params, draw_idx, b_state):
    """Sky 1 sunlit sky with subtle diagonal gouache brushwork + animated wind-swaying upward framing grass."""
    sky1 = pal.get_sky(1)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    canvas[:] = sky1["zenith"][None, None, :] * (1.0 - yt) + sky1["horizon"][None, None, :] * yt

    flat_b = brush_lib["flat"]
    flat_v = brush_lib.get("flat_val")
    b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0

    with se.paint_physics_context(params=params, paper_state=b_state):
        # Gentle steady sky brushwork so sky tooth & subtle drift are visible behind swaying blades
        rng_s = np.random.default_rng(71001)
        drift_x = draw_idx * 2.2 * (W / 1280.0)
        for i in range(14):
            x0 = float(rng_s.uniform(-40, W - 180)) + drift_x
            y0 = float(rng_s.uniform(25, H * 0.56))
            col = sky1["mid_sky"] if (i % 2 == 0) else (sky1["zenith"] * 0.55 + sky1["mid_sky"] * 0.45)
            se.draw_curved_stroke(
                canvas, x0, y0, x0 + 260.0 * (W / 1280.0), y0 - 38.0 * (H / 720.0),
                float(rng_s.uniform(-12.0, 12.0)), 38.0 * (H / 720.0),
                flat_b[i % len(flat_b)], col, None, 0.48,
                val_mod_tex=(flat_v[i % len(flat_v)] if flat_v is not None else None),
                val_strength=0.075, capillary_rim=0.0,
            )
        ugp.draw_upward_framing_grass(
            canvas, W, H, sky1, brush_lib,
            frame_idx=12 + draw_idx, shot="F5",
            b_state=b_state, b_pos_px=b_pos_px,
            sample_bilinear_fn=se._sample_bilinear,
            shallow_rim=False,
        )
    return _finish_frame(canvas, params, frame_idx=12 + draw_idx, b_state=b_state)


def _render_sky5_night_ink(W, H, brush_lib, params, draw_idx, b_state):
    """Sky 5 White-Night DeepestBlue sky with swaying nocturnal rim grass + rising cobalt watercolor ink drops."""
    sky5 = pal.get_sky(5)
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    yt = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    canvas[:] = sky5["zenith"][None, None, :] * (1.0 - yt) + sky5["horizon"][None, None, :] * yt

    ink_a, ink_e, ink_v = brush_lib["ink_alpha"], brush_lib["ink_edge"], brush_lib["ink_var"]
    is_a, is_e, is_v = brush_lib["ink_streak_alpha"], brush_lib["ink_streak_edge"], brush_lib["ink_streak_var"]
    b_pos_px = (params["breath_pos_frac"] * H) if params["enable_breathing"] else 0.0
    s = H / 720.0
    t = float(draw_idx) / 11.0  # 0.0 .. 1.0 over 12 drawings

    # Deterministic rising ink droplets & streaks across the deep cobalt sky opening
    drops = [
        (0.24, 0.56, 30.0, 0.22,  0.035, 0.15, 0),
        (0.36, 0.64, 40.0, 0.28, -0.028, 0.72, 1),
        (0.49, 0.50, 26.0, 0.24,  0.042, 1.30, 2),
        (0.61, 0.66, 44.0, 0.30, -0.032, 2.05, 3),
        (0.73, 0.54, 32.0, 0.25,  0.025, 2.80, 4),
        (0.82, 0.62, 22.0, 0.20, -0.040, 3.40, 5),
        (0.43, 0.36, 20.0, 0.18,  0.022, 4.10, 6),
        (0.68, 0.38, 28.0, 0.22, -0.026, 4.90, 7),
        (0.30, 0.40, 18.0, 0.19,  0.030, 5.50, 0),
    ]
    streaks = [
        (0.34, 0.52, 54.0, 24.0, 0.24, -0.45, 0),
        (0.56, 0.58, 62.0, 28.0, 0.27, -0.32, 1),
        (0.76, 0.48, 48.0, 22.0, 0.22, -0.52, 2),
    ]

    with se.paint_physics_context(params=params, paper_state=b_state):
        ugp.draw_upward_framing_grass(
            canvas, W, H, sky5, brush_lib,
            frame_idx=24 + draw_idx, shot="F5",
            b_state=b_state, b_pos_px=b_pos_px,
            sample_bilinear_fn=se._sample_bilinear,
            shallow_rim=True,
        )
        for i, (xf, yf, rad, rise, sway, ph, bi) in enumerate(drops):
            cx = (xf + sway * math.sin(t * math.pi * 1.4 + ph)) * W
            cy = (yf - rise * t) * H
            ang = ph + 0.35 * t * (1.0 if i % 2 == 0 else -1.0)
            r_px = rad * s
            se.draw_stamp(
                canvas, cx, cy, r_px, r_px * 0.86, ang,
                ink_a[bi % len(ink_a)], pal.INK_NIGHT_CORE,
                edge_tex=ink_e[bi % len(ink_e)], col_edge=pal.INK_NIGHT_RIM,
                alpha_scale=0.92, val_tex=ink_v[bi % len(ink_v)], val_strength=0.14,
            )
        for i, (xf, yf, rx, ry, rise, ang0, bi) in enumerate(streaks):
            cx = (xf + 0.025 * math.cos(t * math.pi * 1.2 + i)) * W
            cy = (yf - rise * t) * H
            se.draw_stamp(
                canvas, cx, cy, rx * s, ry * s, ang0 + 0.14 * t,
                is_a[bi % len(is_a)], pal.INK_NIGHT_CORE,
                edge_tex=is_e[bi % len(is_e)], col_edge=pal.INK_NIGHT_RIM,
                alpha_scale=0.88, val_tex=is_v[bi % len(is_v)], val_strength=0.14,
            )
    return _finish_frame(canvas, params, frame_idx=24 + draw_idx, b_state=b_state)


def _render_task(job):
    """Render one unique drawing (both Before and After) in a worker process."""
    seq_id, draw_slot, shot_id, f24_idx, content_f12, W, H, legacy_p, upgraded_p = job
    brush_lib = _get_worker_brushes()
    sky1 = pal.get_sky(1)
    b_state_b = (content_f12 % 3) if legacy_p["enable_breathing"] else 0
    b_state_a = (content_f12 % 3) if upgraded_p["enable_breathing"] else 0

    if shot_id in ("05-01a", "05-01b"):
        with se.paint_physics_context(params=legacy_p, paper_state=b_state_b):
            cb = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, shot_id, f24_idx, se.draw_curved_stroke, se.draw_stamp)
        img_b, aud_b = _finish_frame(cb, legacy_p, frame_idx=content_f12, b_state=b_state_b)
        with se.paint_physics_context(params=upgraded_p, paper_state=b_state_a):
            ca = yo.render_yuasa_opening_canvas(W, H, sky1, brush_lib, shot_id, f24_idx, se.draw_curved_stroke, se.draw_stamp)
        img_a, aud_a = _finish_frame(ca, upgraded_p, frame_idx=content_f12, b_state=b_state_a)
    elif shot_id == "05-02":
        with se.paint_physics_context(params=legacy_p, paper_state=b_state_b):
            cb = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, f24_idx, se.draw_curved_stroke, se._sample_bilinear)
        img_b, aud_b = _finish_frame(cb, legacy_p, frame_idx=content_f12, b_state=b_state_b)
        with se.paint_physics_context(params=upgraded_p, paper_state=b_state_a):
            ca = yrs.render_rolling_sky_canvas(W, H, sky1, brush_lib, f24_idx, se.draw_curved_stroke, se._sample_bilinear)
        img_a, aud_a = _finish_frame(ca, upgraded_p, frame_idx=content_f12, b_state=b_state_a)
    elif shot_id == "sky1_grass":
        img_b, aud_b = _render_sky1_upward_grass(W, H, brush_lib, legacy_p, draw_slot, b_state_b)
        img_a, aud_a = _render_sky1_upward_grass(W, H, brush_lib, upgraded_p, draw_slot, b_state_a)
    elif shot_id == "sky5_ink":
        img_b, aud_b = _render_sky5_night_ink(W, H, brush_lib, legacy_p, draw_slot - 12, b_state_b)
        img_a, aud_a = _render_sky5_night_ink(W, H, brush_lib, upgraded_p, draw_slot - 12, b_state_a)
    else:
        raise ValueError(f"Unknown shot_id: {shot_id}")

    return (seq_id, draw_slot, shot_id, f24_idx, content_f12, img_b, aud_b, img_a, aud_a)


def _compose_sbs_frame(img_b, img_a, seq_label, shot_id, f24_num, total_f24, draw_num, panel_w=640, panel_h=360, header_h=44):
    """Compose a crisp side-by-side BEFORE vs AFTER video frame with labels and frame counter."""
    b_res = np.array(Image.fromarray(img_b).resize((panel_w, panel_h), Image.LANCZOS))
    a_res = np.array(Image.fromarray(img_a).resize((panel_w, panel_h), Image.LANCZOS))
    total_w = panel_w * 2
    total_h = header_h + panel_h
    if total_h % 2 == 1:
        total_h += 1

    frame = Image.new("RGB", (total_w, total_h), (26, 40, 88))
    draw = ImageDraw.Draw(frame)

    # Top title bar
    top_h = header_h // 2
    draw.rectangle([0, 0, total_w, top_h], fill=(32, 51, 110))
    draw.rectangle([0, top_h, total_w, header_h], fill=(238, 234, 224))
    draw.text((10, 4), f"{seq_label}  |  Shot: {shot_id}", fill=(242, 239, 230))
    counter_txt = f"24fps Frame {f24_num:03d}/{total_f24:03d}  (12fps draw #{draw_num:02d})"
    draw.text((total_w - 285, 4), counter_txt, fill=(244, 230, 190))

    draw.text((10, top_h + 4), "BEFORE (Legacy: enable_tactile_paint=False)", fill=(58, 68, 84))
    draw.text((panel_w + 10, top_h + 4), "AFTER (Track 1 Tactile Gouache: enable_tactile_paint=True)", fill=(32, 51, 110))

    frame.paste(Image.fromarray(b_res), (0, header_h))
    frame.paste(Image.fromarray(a_res), (panel_w, header_h))
    # Subtle 2px warm paper divider between Before and After
    draw.rectangle([panel_w - 1, header_h, panel_w + 1, total_h], fill=(239, 235, 225))
    return np.array(frame, dtype=np.uint8)


def _encode_mp4_24fps(frames_24fps, out_mp4):
    """Encode a list of RGB uint8 frames to web-playable 24fps H.264 MP4 (yuv420p, +faststart) via PyAV."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    H, W, _ = frames_24fps[0].shape
    container = av.open(out_mp4, mode="w", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=24)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "medium"}

    for rgb in frames_24fps:
        vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for packet in stream.encode(vf):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _encode_webp_12fps(frames_12fps, out_webp):
    """Encode unique 12fps drawings to a crisp, lightweight 24-bit inline-playable animated WebP (83ms/frame = 12fps)."""
    os.makedirs(os.path.dirname(out_webp), exist_ok=True)
    pil_frames = [Image.fromarray(rgb) for rgb in frames_12fps]
    pil_frames[0].save(
        out_webp,
        save_all=True,
        append_images=pil_frames[1:],
        duration=83,
        loop=0,
        quality=80,
        method=4,
    )


def _encode_gif_12fps(frames_12fps, out_gif):
    """Encode unique 12fps drawings to a smooth, lightweight inline-playable animated GIF (83ms/frame = 12fps)."""
    os.makedirs(os.path.dirname(out_gif), exist_ok=True)
    pil_frames = []
    for rgb in frames_12fps:
        im = Image.fromarray(rgb)
        # Adaptive 256-color palette per frame keeps painterly gradients clean without banding
        q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
        pil_frames.append(q)
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=83,  # ~12fps matching exact on-2s cadence
        loop=0,
        optimize=True,
        disposal=2,
    )


def _region_masks(seq_id, shot_id, H, W):
    """Return boolean masks (steady_sky_mask, moving_mask) for temporal stability measurement."""
    yy, xx = np.mgrid[0:H, 0:W]
    if seq_id == "seq1_05_01ab_opening":
        steady = yy < int(0.28 * H)
        moving = yy >= int(0.55 * H)
    elif seq_id == "seq2_05_02_rolling_sky":
        rr = np.sqrt((xx - 0.50 * W) ** 2 + (yy - 0.45 * H) ** 2)
        steady = rr < (0.32 * H)
        moving = rr >= (0.42 * H)
    else:
        if shot_id == "sky1_grass":
            steady = (yy >= int(0.08 * H)) & (yy < int(0.40 * H)) & (xx >= int(0.26 * W)) & (xx < int(0.74 * W))
            moving = (yy >= int(0.62 * H)) | (xx < int(0.18 * W)) | (xx >= int(0.82 * W))
        else:
            steady = (yy >= int(0.04 * H)) & (yy < int(0.24 * H)) & (xx < int(0.20 * W))
            moving = (yy >= int(0.22 * H)) & (yy < int(0.80 * H)) & (xx >= int(0.20 * W)) & (xx < int(0.88 * W))
    return steady, moving


def _compute_temporal_metrics(seq_id, drawings):
    """Compute frame-to-frame stability metrics across consecutive unique drawings (excluding hard cuts)."""
    H, W, _ = drawings[0]["before"].shape

    def eval_side(key):
        mad_all, mad_sky, mad_mov = [], [], []
        hf_all, hf_sky, hf_mov = [], [], []
        for i in range(len(drawings) - 1):
            if drawings[i]["shot_id"] != drawings[i + 1]["shot_id"]:
                continue  # skip hard cut boundary
            f0 = drawings[i][key].astype(np.float32)
            f1 = drawings[i + 1][key].astype(np.float32)
            diff = np.abs(f1 - f0)
            steady_m, moving_m = _region_masks(seq_id, drawings[i]["shot_id"], H, W)
            mad_all.append(float(np.mean(diff)))
            mad_sky.append(float(np.mean(diff[steady_m])))
            mad_mov.append(float(np.mean(diff[moving_m])))

        for i in range(1, len(drawings) - 1):
            if not (drawings[i - 1]["shot_id"] == drawings[i]["shot_id"] == drawings[i + 1]["shot_id"]):
                continue
            fm1 = drawings[i - 1][key].astype(np.float32)
            f0 = drawings[i][key].astype(np.float32)
            fp1 = drawings[i + 1][key].astype(np.float32)
            # Second-difference temporal energy: isolates 12Hz oscillation/boil from smooth linear motion
            d2 = np.abs(fp1 - 2.0 * f0 + fm1)
            steady_m, moving_m = _region_masks(seq_id, drawings[i]["shot_id"], H, W)
            hf_all.append(float(np.mean(d2)))
            hf_sky.append(float(np.mean(d2[steady_m])))
            hf_mov.append(float(np.mean(d2[moving_m])))

        return {
            "mad_overall_u8": round(float(np.mean(mad_all)), 4),
            "mad_steady_sky_u8": round(float(np.mean(mad_sky)), 4),
            "mad_moving_region_u8": round(float(np.mean(mad_mov)), 4),
            "hf_temporal_d2_overall_u8": round(float(np.mean(hf_all)), 4),
            "hf_temporal_d2_steady_sky_u8": round(float(np.mean(hf_sky)), 4),
            "hf_temporal_d2_moving_u8": round(float(np.mean(hf_mov)), 4),
            "pairs_evaluated": len(mad_all),
            "triplets_evaluated": len(hf_all),
        }

    m_b = eval_side("before")
    m_a = eval_side("after")

    def ratio(a_val, b_val):
        return round(float(a_val / max(b_val, 1e-6)), 4)

    return {
        "before": m_b,
        "after": m_a,
        "flicker_ratio_overall": ratio(m_a["mad_overall_u8"], m_b["mad_overall_u8"]),
        "flicker_ratio_steady_sky": ratio(m_a["mad_steady_sky_u8"], m_b["mad_steady_sky_u8"]),
        "flicker_ratio_moving": ratio(m_a["mad_moving_region_u8"], m_b["mad_moving_region_u8"]),
        "hf_boil_ratio_overall": ratio(m_a["hf_temporal_d2_overall_u8"], m_b["hf_temporal_d2_overall_u8"]),
        "hf_boil_ratio_steady_sky": ratio(m_a["hf_temporal_d2_steady_sky_u8"], m_b["hf_temporal_d2_steady_sky_u8"]),
        "hf_boil_ratio_moving": ratio(m_a["hf_temporal_d2_moving_u8"], m_b["hf_temporal_d2_moving_u8"]),
    }


def _save_temporal_inspection_strip(drawings, indices, title, out_png):
    """Save a 6-drawing consecutive contact strip + 5x amplified frame-to-frame diff PNG (Before vs After)."""
    sel = [drawings[i] for i in indices]
    n = len(sel)
    tw, th = 224, 126
    pad = 8
    header_h = 34
    lbl_h = 20

    total_w = pad + n * (tw + pad)
    total_h = header_h + 4 * (lbl_h + th + pad) + pad
    sheet = Image.new("RGB", (total_w, total_h), (239, 235, 225))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, total_w, header_h], fill=(32, 51, 110))
    draw.text((pad, 10), title, fill=(242, 239, 230))

    y = header_h + pad // 2
    rows = [
        ("ROW 1: BEFORE (Legacy) - 6 Consecutive Unique Drawings", "before", False),
        ("ROW 2: BEFORE 5x Amplified Frame-to-Frame Diff (|B[t+1] - B[t]| * 5)", "before", True),
        ("ROW 3: AFTER (Track 1 Tactile Gouache) - 6 Consecutive Unique Drawings", "after", False),
        ("ROW 4: AFTER 5x Amplified Frame-to-Frame Diff (|A[t+1] - A[t]| * 5)", "after", True),
    ]
    for r_lbl, key, is_diff in rows:
        draw.text((pad, y), r_lbl, fill=(32, 51, 110) if key == "after" else (58, 68, 84))
        y += lbl_h
        if not is_diff:
            for j, d in enumerate(sel):
                im = Image.fromarray(d[key]).resize((tw, th), Image.LANCZOS)
                x = pad + j * (tw + pad)
                sheet.paste(im, (x, y))
                draw.rectangle([x, y, x + 84, y + 15], fill=(24, 34, 62))
                draw.text((x + 4, y + 2), f"f24={d['f24']:03d} d{d['draw_slot']:02d}", fill=(244, 230, 190))
        else:
            for j in range(n - 1):
                x = pad + j * (tw + pad) + (tw + pad) // 2
                if sel[j]["shot_id"] != sel[j + 1]["shot_id"]:
                    draw.rectangle([x, y, x + tw, y + th], fill=(32, 51, 110))
                    draw.text((x + 36, y + th // 2 - 12), "HARD CUT BOUNDARY", fill=(244, 230, 190))
                    draw.text((x + 30, y + th // 2 + 4), f"{sel[j]['shot_id']} -> {sel[j+1]['shot_id']}", fill=(214, 224, 240))
                    continue
                f0 = sel[j][key].astype(np.float32)
                f1 = sel[j + 1][key].astype(np.float32)
                diff5 = np.clip(np.abs(f1 - f0) * 5.0, 0, 255).astype(np.uint8)
                im = Image.fromarray(diff5).resize((tw, th), Image.LANCZOS)
                sheet.paste(im, (x, y))
                mad = float(np.mean(np.abs(f1 - f0)))
                draw.rectangle([x, y, x + 114, y + 15], fill=(24, 34, 62))
                draw.text((x + 4, y + 2), f"d{sel[j]['draw_slot']:02d}->d{sel[j+1]['draw_slot']:02d} MAD={mad:.2f}", fill=(244, 230, 190))
        y += th + pad

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    sheet.save(out_png)


def build_sequence_specs():
    """Return the 3 sequence definitions and their unique 12fps drawing jobs."""
    specs = []

    # 1) 05-01a + 05-01b Continuous Opening (f24=0..65, 66 frames = 33 unique drawings on 2s)
    seq1_jobs = []
    for d in range(33):
        f24 = d * 2
        shot_id = "05-01a" if f24 < 22 else "05-01b"
        seq1_jobs.append((d, shot_id, f24, d))
    specs.append({
        "id": "seq1_05_01ab_opening",
        "title": "Seq 1: 05-01a + 05-01b Continuous Opening (66f / 2.75s @ 24fps)",
        "mp4_name": "01_seq_05_01ab_opening_before_vs_after_24fps.mp4",
        "gif_name": "01_seq_05_01ab_opening_before_vs_after.gif",
        "strip_name": "01_temporal_strip_05_01ab.png",
        "strip_indices": [14, 15, 16, 17, 18, 19],  # 6 consecutive 05-01b drawings across meadow & cloud-shadow wave
        "jobs": seq1_jobs,
    })

    # 2) 05-02 Rolling Sky + Backlit Curved Grass (f24=88..131, 44 frames = 22 unique drawings on 2s)
    seq2_jobs = []
    for d in range(22):
        f24 = 88 + d * 2
        seq2_jobs.append((d, "05-02", f24, f24 // 2))
    specs.append({
        "id": "seq2_05_02_rolling_sky",
        "title": "Seq 2: 05-02 Rolling Sky + Backlit Grass (44f / 1.83s @ 24fps)",
        "mp4_name": "02_seq_05_02_rolling_sky_before_vs_after_24fps.mp4",
        "gif_name": "02_seq_05_02_rolling_sky_before_vs_after.gif",
        "strip_name": "02_temporal_strip_05_02.png",
        "strip_indices": [6, 7, 8, 9, 10, 11],
        "jobs": seq2_jobs,
    })

    # 3) Upward Backlit Grass (Sky 1, 24f) + White-Night Cobalt Ink Drops (Sky 5, 24f) = 48 frames / 2.0s @ 24fps
    seq3_jobs = []
    for d in range(24):
        f24 = d * 2
        shot_id = "sky1_grass" if d < 12 else "sky5_ink"
        seq3_jobs.append((d, shot_id, f24, d))
    specs.append({
        "id": "seq3_sky1_grass_sky5_ink",
        "title": "Seq 3: Sky 1 Backlit Grass + Sky 5 Night Ink Drops (48f / 2.00s @ 24fps)",
        "mp4_name": "03_seq_sky1_grass_sky5_ink_before_vs_after_24fps.mp4",
        "gif_name": "03_seq_sky1_grass_sky5_ink_before_vs_after.gif",
        "strip_name": "03_temporal_strip_sky1_sky5.png",
        "strip_indices": [2, 3, 4, 14, 15, 16],  # 3 consecutive Sky 1 grass + 3 consecutive Sky 5 rising ink drops
        "jobs": seq3_jobs,
    })

    return specs


def main():
    parser = argparse.ArgumentParser(description="Track 1 Round 3 Motion Verification & Temporal Audit")
    parser.add_argument("--workers", type=int, default=min(6, max(1, os.cpu_count() or 2)))
    parser.add_argument("--audit-tag", type=str, default="final", help="Optional tag saved into temporal_audit.json")
    parser.add_argument("--skip-media", action="store_true", help="Only render strips + temporal_audit.json (skip MP4/GIF)")
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    # Ensure brush cache exists before spawning workers
    br.build_or_load_brush_library(force_rebuild=False)

    W, H = 1280, 720
    specs = build_sequence_specs()

    all_jobs = []
    for sp in specs:
        for (draw_slot, shot_id, f24_idx, content_f12) in sp["jobs"]:
            all_jobs.append((sp["id"], draw_slot, shot_id, f24_idx, content_f12, W, H, LEGACY_PARAMS, UPGRADED_PARAMS))

    print(f"Rendering {len(all_jobs)} unique Before+After drawing pairs ({len(all_jobs) * 2} 720p frames) with {args.workers} workers...")
    results_by_seq = {sp["id"]: {} for sp in specs}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_render_task, all_jobs):
            seq_id, draw_slot, shot_id, f24_idx, content_f12, img_b, aud_b, img_a, aud_a = res
            results_by_seq[seq_id][draw_slot] = {
                "draw_slot": draw_slot,
                "shot_id": shot_id,
                "f24": f24_idx,
                "content_f12": content_f12,
                "before": img_b,
                "audit_before": aud_b,
                "after": img_a,
                "audit_after": aud_a,
            }

    t_ren = time.time() - t_start
    print(f"Finished rendering all drawings in {t_ren:.1f}s. Computing temporal audits & exporting media...")

    total_unique_frames_audited = 0
    total_24fps_frames = 0
    total_color_warnings = 0
    audit_report = {
        "audit_tag": args.audit_tag,
        "resolution": [W, H],
        "anchor_cold_press_tooth": bool(UPGRADED_PARAMS.get("anchor_cold_press_tooth", False)),
        "enable_breathing": bool(UPGRADED_PARAMS.get("enable_breathing", True)),
        "sequences": {},
    }

    for sp in specs:
        seq_id = sp["id"]
        drawings = [results_by_seq[seq_id][i] for i in range(len(sp["jobs"]))]
        n_draws = len(drawings)
        n_f24 = n_draws * 2
        total_24fps_frames += n_f24

        # Forbidden-color audit across 100% of rendered frames (Before + After)
        seq_warnings = 0
        max_pink = max_cyan = max_blk = max_wht = 0.0
        for d in drawings:
            for side_key in ("audit_before", "audit_after"):
                aud = d[side_key]
                total_unique_frames_audited += 1
                if not aud["ok"]:
                    seq_warnings += 1
                    total_color_warnings += 1
                max_pink = max(max_pink, float(aud["pink_magenta_pct"]))
                max_cyan = max(max_cyan, float(aud["cyan_teal_pct"]))
                max_blk = max(max_blk, float(aud["pure_black_pct"]))
                max_wht = max(max_wht, float(aud["pure_white_pct"]))

        t_metrics = _compute_temporal_metrics(seq_id, drawings)
        strip_path = os.path.join(OUT_DIR, sp["strip_name"])
        _save_temporal_inspection_strip(
            drawings, sp["strip_indices"],
            f"Temporal Inspection ({args.audit_tag}) - {sp['title']}",
            strip_path,
        )

        mp4_path = os.path.join(OUT_DIR, sp["mp4_name"])
        gif_path = os.path.join(OUT_DIR, sp["gif_name"])
        webp_name = sp["gif_name"].replace(".gif", ".webp")
        webp_path = os.path.join(OUT_DIR, webp_name)
        mp4_size_kb = None
        gif_size_kb = None
        webp_size_kb = None

        if not args.skip_media:
            mp4_frames = []
            gif_frames = []
            for d in drawings:
                # Two 24fps frames per unique drawing (on-2s cadence) with accurate 24fps frame counter
                for sub in (0, 1):
                    f24_disp = d["draw_slot"] * 2 + sub + 1
                    sbs_hd = _compose_sbs_frame(
                        d["before"], d["after"], sp["title"], d["shot_id"],
                        f24_disp, n_f24, d["draw_slot"] + 1,
                        panel_w=640, panel_h=360, header_h=44,
                    )
                    mp4_frames.append(sbs_hd)
                # One 12fps frame per unique drawing for lightweight inline WebP/GIF (960px wide)
                sbs_gif = _compose_sbs_frame(
                    d["before"], d["after"], sp["title"], d["shot_id"],
                    d["draw_slot"] * 2 + 1, n_f24, d["draw_slot"] + 1,
                    panel_w=480, panel_h=270, header_h=40,
                )
                gif_frames.append(sbs_gif)

            _encode_mp4_24fps(mp4_frames, mp4_path)
            _encode_webp_12fps(gif_frames, webp_path)
            _encode_gif_12fps(gif_frames, gif_path)
            mp4_size_kb = round(os.path.getsize(mp4_path) / 1024.0, 1)
            webp_size_kb = round(os.path.getsize(webp_path) / 1024.0, 1)
            gif_size_kb = round(os.path.getsize(gif_path) / 1024.0, 1)

        audit_report["sequences"][seq_id] = {
            "title": sp["title"],
            "unique_drawings": n_draws,
            "frames_24fps": n_f24,
            "duration_sec": round(n_f24 / 24.0, 2),
            "forbidden_color_audit": {
                "frames_checked": n_draws * 2,
                "color_warnings": seq_warnings,
                "all_ok": seq_warnings == 0,
                "max_pink_magenta_pct": round(max_pink, 5),
                "max_cyan_teal_pct": round(max_cyan, 5),
                "max_pure_black_pct": round(max_blk, 5),
                "max_pure_white_pct": round(max_wht, 5),
            },
            "temporal_stability": t_metrics,
            "outputs": {
                "mp4": sp["mp4_name"],
                "mp4_size_kb": mp4_size_kb,
                "webp": webp_name,
                "webp_size_kb": webp_size_kb,
                "gif": sp["gif_name"],
                "gif_size_kb": gif_size_kb,
                "temporal_strip": sp["strip_name"],
            },
        }
        print(
            f"[{seq_id}] color_warnings={seq_warnings} | "
            f"steady_sky MAD: B={t_metrics['before']['mad_steady_sky_u8']:.2f} A={t_metrics['after']['mad_steady_sky_u8']:.2f} "
            f"(ratio={t_metrics['flicker_ratio_steady_sky']:.3f}) | "
            f"HF boil steady_sky ratio={t_metrics['hf_boil_ratio_steady_sky']:.3f} | "
            f"MP4={mp4_size_kb}KB GIF={gif_size_kb}KB"
        )

    audit_report["summary"] = {
        "total_24fps_frames_rendered": total_24fps_frames,
        "total_unique_before_after_frames_audited": total_unique_frames_audited,
        "color_warnings": total_color_warnings,
        "all_ok": total_color_warnings == 0,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    audit_json = os.path.join(OUT_DIR, "temporal_audit.json")
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"\nSaved temporal_audit.json -> {audit_json} (total_color_warnings={total_color_warnings}, elapsed={audit_report['summary']['elapsed_sec']}s)")
    if total_color_warnings > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
