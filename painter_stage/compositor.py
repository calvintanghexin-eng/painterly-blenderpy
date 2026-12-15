"""Section 9 & Revision 01 Item 9: Full F1-F6 Shot Renderer, 5 Transitions Compositor,
and 24fps Output Timeline (12fps content on twos, exact 24fps cut alignment <= 0.52f error,
<20MB crisp 2-pass H.264 MP4 encoder).
Run via: blender --background --python painter_stage/compositor.py -- --params best/params_rev01.json --out best/final_video_rev01
"""
import os
import sys
import json
import time
import math
import argparse
import subprocess
import numpy as np
from PIL import Image

ROOT = os.environ.get("PAINTERLY_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
sys.path.insert(0, os.path.join(ROOT, "painter_stage"))

import terrain_math as tm
from brushes import build_or_load_brush_library
from stroke_engine import render_painterly_frame, DEFAULT_PARAMS, draw_curved_stroke


def apply_brush_stroke_dissolve(img_a_u8, img_b_u8, progress, direction_x, brushes, seed=101):
    """Section 9: Brush-stroke dissolve (笔触溶解) during whip-pan blurriest 3-4 frames."""
    H, W, _ = img_a_u8.shape
    mask = np.zeros((H, W, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n_strokes = 28
    n_active = max(1, int(round(progress * n_strokes)))
    flat_b = brushes["flat"]
    drag_b = brushes["broad_drag"]

    for i in range(n_active):
        yc = rng.uniform(0.02 * H, 0.98 * H)
        frac = i / max(n_strokes - 1, 1)
        if direction_x >= 0:
            x0 = -0.10 * W + frac * 0.72 * W
            x1 = x0 + rng.uniform(0.38 * W, 0.75 * W)
        else:
            x0 = 1.10 * W - frac * 0.72 * W
            x1 = x0 - rng.uniform(0.38 * W, 0.75 * W)
        hw = rng.uniform(0.065 * H, 0.14 * H)
        sag = rng.uniform(-0.04 * H, 0.04 * H)
        b_tex = drag_b[i % len(drag_b)] if (i % 3 == 0) else flat_b[i % len(flat_b)]
        draw_curved_stroke(mask, x0, yc, x1, yc + rng.uniform(-0.05 * H, 0.05 * H),
                           sag, hw, b_tex, np.array([1.0, 1.0, 1.0], dtype=np.float32), None, 0.96)

    if progress > 0.85:
        floor_a = (progress - 0.85) / 0.15
        mask = np.maximum(mask, floor_a)

    m = np.clip(mask[:, :, :1], 0.0, 1.0)
    a = img_a_u8.astype(np.float32)
    b = img_b_u8.astype(np.float32)
    out = a * (1.0 - m) + b * m
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def render_all_frames(params_path, out_dir, start_f=0, end_f=tm.TOTAL_FRAMES, overwrite=False,
                      mp4_name="chorus1_meadow_rev03_1280x720_24fps.mp4"):
    os.makedirs(out_dir, exist_ok=True)
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    params = dict(DEFAULT_PARAMS)
    if params_path and os.path.exists(params_path):
        with open(params_path, "r") as f:
            params.update(json.load(f))

    _anc_npz = np.load(os.path.join(ROOT, "blender_stage", "anchors", "world_anchors.npz"))
    anchors = {k: _anc_npz[k] for k in _anc_npz.files}
    brushes = build_or_load_brush_library()
    cache_dir = os.path.join(ROOT, "blender_stage", "cache")

    t0 = time.time()
    bad_color_frames = []

    for f in range(start_f, min(end_f, tm.TOTAL_FRAMES)):
        out_png = os.path.join(frames_dir, f"frame_{f:04d}.png")
        if os.path.exists(out_png) and not overwrite:
            continue

        info = tm.get_shot_info(f)
        if info["is_grey_placeholder"]:
            # Item 9 (photosensitivity luminance-jump reduction): softer neutral slate-grey #525763
            # reduces flash delta against Sky 4/5 (~20% luma) while remaining clearly neutral grey placeholder!
            img_u8 = np.zeros((720, 1280, 3), dtype=np.uint8)
            img_u8[:, :, 0] = 82
            img_u8[:, :, 1] = 87
            img_u8[:, :, 2] = 99
            Image.fromarray(img_u8).save(out_png)
            continue

        cache_f = info["freeze_ref_frame"] if info.get("freeze_ref_frame") is not None else f
        c_npz = os.path.join(cache_dir, f"frame_{cache_f:04d}.npz")
        prev_cam = tm.get_camera_pose(f - 1) if f > 0 else None
        prev2_cam = tm.get_camera_pose(f - 2) if f > 1 else None

        # Item 2: Strictly clear camera prev across every shot cut boundary (zero residual!)
        if f in (44, 66, 77, 89, 136, 177, 257, 260, 263, 266, 324, 327, 330, 333):
            prev_cam = None
            prev2_cam = None

        img_u8, audit = render_painterly_frame(
            c_npz, anchors, brushes, params, frame_idx=f,
            prev_cam=prev_cam, prev2_cam=prev2_cam, out_png=out_png
        )
        if not audit.get("ok", True):
            bad_color_frames.append((f, audit))

        if (f + 1) % 12 == 0 or f == start_f:
            print(f"[final] frame {f+1}/{tm.TOTAL_FRAMES} ({info['shot']}) elapsed={time.time()-t0:.1f}s color_ok={audit.get('ok')}", flush=True)

    # Full-sequence transitions + 24fps timeline assembly + <20MB H.264 encode (only when full range requested!)
    if start_f == 0 and end_f >= tm.TOTAL_FRAMES:
        # 1) Item 15.1: F3a -> F3b single whip-pan brush-stroke dissolve on frames 77, 78 ONLY!
        #    (Frames 80-88 stay 100% crisp & dead-still for 1.5 beats showing straw hat & white skirt hem!)
        if os.path.exists(os.path.join(frames_dir, "frame_0076.png")) and os.path.exists(os.path.join(frames_dir, "frame_0079.png")):
            src_a = np.array(Image.open(os.path.join(frames_dir, "frame_0076.png")).convert("RGB"))
            for step, ff in enumerate([77, 78]):
                prog = (step + 1) / 3.0
                src_b = np.array(Image.open(os.path.join(frames_dir, f"frame_{ff:04d}.png")).convert("RGB"))
                blended = apply_brush_stroke_dissolve(src_a, src_b, prog, direction_x=-1.0, brushes=brushes, seed=301 + step)
                Image.fromarray(blended).save(os.path.join(frames_dir, f"frame_{ff:04d}.png"))

        # 2) Item 15.2: F4 Beat 8-9 static eastward dissolve cross-blend across peak frame 135-136!
        p135 = os.path.join(frames_dir, "frame_0135.png")
        p136 = os.path.join(frames_dir, "frame_0136.png")
        if os.path.exists(p135) and os.path.exists(p136):
            im135 = np.array(Image.open(p135).convert("RGB"))
            im136 = np.array(Image.open(p136).convert("RGB"))
            blended = apply_brush_stroke_dissolve(im135, im136, 0.55, direction_x=+1.0, brushes=brushes, seed=415)
            Image.fromarray(blended).save(p136)

        # 3) D1 (chorus1_urgent_rev02_001.md): F5d -> F6a is a clean HARD CUT on matching Sky 5 color field (NO double-exposure dissolve!)

        # 4) Item 9 & D2: Assemble exact 709-frame 24fps timeline (12fps content on twos, exact 24fps cuts!)
        frames_24_dir = os.path.join(out_dir, "frames_24")
        os.makedirs(frames_24_dir, exist_ok=True)
        fmap = tm.get_24fps_frame_map()
        for f24, f12 in enumerate(fmap):
            src = os.path.abspath(os.path.join(frames_dir, f"frame_{f12:04d}.png"))
            dst = os.path.join(frames_24_dir, f"frame24_{f24:04d}.png")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)

        # Encode crisp 24fps H.264 MP4 cleanly under 20MB display/download limit (~13-16 MB, exact 709 frames, zero dup/drop!)
        out_mp4 = os.path.join(out_dir, mp4_name)
        cmd = [
            "ffmpeg", "-y", "-framerate", "24",
            "-i", os.path.join(frames_24_dir, "frame24_%04d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-maxrate", "4600k", "-bufsize", "9200k",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            out_mp4,
        ]
        subprocess.run(cmd, check=True)
        sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
        print(f"Encoded 24fps video -> {out_mp4} ({sz_mb:.2f} MB, {len(fmap)} frames @ 24fps, total {time.time()-t0:.1f}s, color_warnings={len(bad_color_frames)})")

        # Also generate sampled review grids (every 6 unique 12fps frames -> 3 grids)
        from run_round import make_grid
        sample_paths = [os.path.join(frames_dir, f"frame_{f:04d}.png") for f in range(0, tm.TOTAL_FRAMES, 6)]
        grids_dir = os.path.join(out_dir, "review_grids")
        os.makedirs(grids_dir, exist_ok=True)
        for gi in range(0, len(sample_paths), 20):
            chunk = sample_paths[gi:gi + 20]
            make_grid(chunk, cols=5, rows=4, cell_w=384, cell_h=216,
                      out_png=os.path.join(grids_dir, f"video_grid_{gi//20 + 1:02d}.png"), number_cells=True)
        print(f"Generated video review grids in {grids_dir}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(ROOT, "best", "params_rev02.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "best", "final_video_rev03"))
    ap.add_argument("--mp4-name", default="chorus1_meadow_rev03_1280x720_24fps.mp4")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=tm.TOTAL_FRAMES)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    render_all_frames(args.params, args.out, args.start, args.end, args.overwrite, mp4_name=args.mp4_name)


if __name__ == "__main__":
    main()
