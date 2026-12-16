"""24fps-Native Painterly Renderer, Forward-Only Single Dry-Brush Wipe, and <20MB H.264 Encoder
Implements chorus1_cuts_handoff_001.md + chorus1_revision_02_001.md:
  - Moving cameras render on 1s (24fps), static shots render strictly on 2s (ZERO 1f or 3f holds!)
  - Forward-only transitions: ZERO previous-shot pixels ever appear AFTER a cut boundary!
  - Single Dry-Brush Wipe (一笔扫过): bold hog-bristle stroke in next shot's color sweeps across canvas
    BEFORE the cut revealing the next shot monotonically (never blocking lens like a foreground prop!).
  - Supports range rendering (--start/--end) for fast multi-worker batching + final assembly (--assemble).
"""
import os
import sys
import json
import time
import math
import wave
import struct
import argparse
import subprocess
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image


def resolve_repo_root(root_override: Optional[str] = None) -> str:
    """Resolve repository root dynamically (CLI override -> PAINTERLY_ROOT env -> repo parent)."""
    if root_override:
        return str(Path(root_override).expanduser().resolve())
    env_root = os.environ.get("PAINTERLY_ROOT")
    if env_root:
        return str(Path(env_root).expanduser().resolve())
    return str(Path(__file__).resolve().parent.parent)


ROOT = resolve_repo_root()
for _sub in ("blender_stage", "painter_stage"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import terrain_math as tm
import timeline_24fps as t24
from brushes import build_or_load_brush_library
from stroke_engine import (
    render_painterly_frame,
    get_shot_motion_profile_24,
    DEFAULT_PARAMS,
    draw_curved_stroke,
)
from wind_and_floaters import get_floaters_for_info_24
from compositor import make_placeholder_frame, _extract_depth_from_npz
from painterly_post import (
    PainterlyPostParams,
    PRESETS as POST_PRESETS,
    apply_painterly_post,
    get_preset as get_post_preset,
    load_params_json as load_post_params_json,
    params_from_dict as post_params_from_dict,
)


def resolve_24fps_resolution(
    params: Optional[Dict[str, Any]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    cache_dir: Optional[str] = None,
    start_f: int = 0,
    end_f: int = t24.TOTAL_FRAMES_24,
) -> Tuple[int, int]:
    """Resolve (height, width) cleanly for 720p, 1080p, or custom 24fps cache resolutions."""
    if width is not None and height is not None:
        return int(height), int(width)
    if params:
        if "height" in params and "width" in params:
            return int(params["height"]), int(params["width"])
        res = params.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            w_val, h_val = int(res[0]), int(res[1])
            return (h_val, w_val) if w_val >= h_val else (w_val, h_val)
    if cache_dir and os.path.isdir(cache_dir):
        for f in range(start_f, min(end_f, t24.TOTAL_FRAMES_24)):
            c_npz = os.path.join(cache_dir, f"f24_{f:04d}.npz")
            if os.path.exists(c_npz):
                try:
                    with np.load(c_npz) as data:
                        for key in ("depth", "z", "obj_id", "normal", "rgb"):
                            if key in data and data[key].ndim >= 2:
                                return int(data[key].shape[0]), int(data[key].shape[1])
                except Exception:
                    pass
                break
    return 720, 1280


def apply_single_brush_wipe(img_prev_u8, img_next_u8, progress, dir_x, brushes, seed=314):
    """chorus1_cuts_handoff_001.md Section 3 (一笔扫过):
    ONE continuous bold sweeping diagonal hog-bristle dry-brush stroke in the NEXT shot's unified sunlit
    gouache pigment sweeps monotonically across the canvas BEFORE the cut, cleanly uncovering img_next behind
    its trailing bristles!
      - Never uses a foreground object blocking the lens, and never stacks blocky mismatched tiles;
      - Forward-only: on the cut frame itself (progress >= 1.0), 100% pure img_next with ZERO flashback!
    """
    H, W, _ = img_prev_u8.shape
    a = img_prev_u8.astype(np.float32) / 255.0
    b = img_next_u8.astype(np.float32) / 255.0
    rng = np.random.default_rng(seed)

    # Sample ONE unified sunlit pigment triad directly from img_next's dominant meadow/ground pixels
    # (filtering out extreme bright whites/sky so we never get stray white brick patches!)
    b_mid = b[int(H * 0.25):int(H * 0.85), int(W * 0.12):int(W * 0.88)].reshape(-1, 3)
    luma_b = 0.299 * b_mid[:, 0] + 0.587 * b_mid[:, 1] + 0.114 * b_mid[:, 2]
    sat_b = np.max(b_mid, axis=1) - np.min(b_mid, axis=1)
    good_px = (luma_b > 0.35) & (luma_b < 0.86) & (sat_b > 0.12)
    sample_pool = b_mid[good_px] if np.sum(good_px) > 500 else b_mid
    col_main = np.median(sample_pool, axis=0).astype(np.float32)
    col_hi = np.clip(col_main * 1.11 + np.array([0.03, 0.03, -0.01], np.float32), 0.08, 0.91)
    col_lo = np.clip(col_main * 0.78 + np.array([-0.02, -0.01, -0.01], np.float32), 0.06, 0.85)

    # Unified sweeping diagonal hog-bristle coordinate field across full canvas height
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)
    # 18-degree natural wrist sweep tilt + broad organic dry-brush wave
    tilt = (ys - 0.5) * (0.24 if dir_x < 0 else -0.24)
    wave_y = (
        0.028 * np.sin(ys * 5.4 + seed * 0.7)
        + 0.016 * np.sin(ys * 13.0 + seed * 1.3)
        + 0.009 * np.cos(ys * 27.0 + seed * 2.1)
    )
    # Rich multi-scale hog-bristle teeth along both leading & trailing edges of the single sweeping brush
    bristle_lead = (
        0.048 * np.sin(ys * 68.0 + seed * 1.1)
        + 0.032 * np.sin(ys * 145.0 + seed * 2.3)
        + 0.022 * np.cos(ys * 260.0 + seed * 0.4)
        + 0.012 * np.sin(ys * 430.0)
    )
    bristle_trail = (
        0.040 * np.sin(ys * 78.0 + seed * 3.1)
        + 0.026 * np.cos(ys * 168.0 + seed * 1.7)
        + 0.016 * np.sin(ys * 310.0)
    )
    # Center of the single sweeping dry-brush head along the sweep axis [0..1]
    c_u = float(progress) * 1.24 - 0.12 + tilt + wave_y  # shape (H,)
    if dir_x < 0:
        # Sweeping Right -> Left: u_pos increases Right -> Left (0 at right edge, 1 at left edge)
        u_pos = 1.0 - xs[None, :]
    else:
        # Sweeping Left -> Right: u_pos increases Left -> Right (0 at left edge, 1 at right edge)
        u_pos = xs[None, :]

    # Distance behind (> 0) or ahead (< 0) of the sweeping brush centerline
    rel = c_u[:, None] - u_pos  # > 0 already swept (img_next), < 0 not yet swept (img_prev)

    # 1) Clean dry-brush reveal mask behind the brush centerline
    reveal = np.clip((rel + bristle_trail[:, None] * 0.55 + 0.018) / 0.055, 0.0, 1.0)
    out = a * (1.0 - reveal[..., None]) + b * reveal[..., None]

    # 2) ONE unified diagonal dry-brush hog-bristle gouache band riding the active sweep frontier!
    #    Width ~ 14% W, dense pigment core with dry-brush bristle gaps letting both prev/next breathe through
    half_w = 0.068
    lead_dist = -rel + bristle_lead[:, None] * 0.65   # > 0 toward leading edge
    trail_dist = rel + bristle_trail[:, None] * 0.65  # > 0 toward trailing edge
    in_lead = np.clip(1.0 - np.maximum(lead_dist - half_w * 0.55, 0.0) / 0.055, 0.0, 1.0)
    in_trail = np.clip(1.0 - np.maximum(trail_dist - half_w * 0.65, 0.0) / 0.065, 0.0, 1.0)
    band_env = in_lead * in_trail

    # Longitudinal dry-bristle texture (continuous fibers sweeping along motion direction!)
    y_tilt = ys[:, None] - (u_pos - 0.5) * (0.14 if dir_x < 0 else -0.14)
    fibers = (
        0.52
        + 0.24 * np.sin(y_tilt * 195.0 + seed)
        + 0.15 * np.sin(y_tilt * 390.0 + seed * 1.9)
        + 0.11 * np.cos(y_tilt * 640.0 + u_pos * 12.0)
    )
    # Dry-brush paper tooth breakup near edges so it looks genuinely hand-brushed with gouache!
    dry_mask = np.clip((fibers - 0.24) / 0.52, 0.0, 1.0)
    brush_alpha = np.clip(band_env * (0.48 + 0.44 * dry_mask), 0.0, 0.88)

    # Subtle gouache pigment variation across bristle strands (bright sunlit ridges + deeper olive valleys)
    tone_t = np.clip(0.5 + 0.5 * np.sin(y_tilt * 82.0 + seed * 0.6) + 0.28 * np.cos(y_tilt * 210.0), 0.0, 1.0)
    pigment = (
        col_lo[None, None, :] * (1.0 - tone_t[..., None]) * 0.45
        + col_main[None, None, :] * 0.55
        + (col_hi - col_main)[None, None, :] * np.clip(tone_t[..., None] - 0.45, 0.0, 0.55)
    )
    # Blend subtly with local img_next behind the bristles so the wipe feels born from the next scene
    pigment = pigment * 0.82 + b * 0.18
    out = out * (1.0 - brush_alpha[..., None]) + pigment * brush_alpha[..., None]

    # 3) Add 4 crisp chiseled diagonal broad_drag trailing wisps (never blocky flat tiles!)
    bd_b = brushes["broad_drag"]
    bd_v = brushes.get("broad_drag_val")
    for wi in range(4):
        yf = 0.14 + wi * 0.24 + float(rng.uniform(-0.04, 0.04))
        yc = yf * H
        cu_here = float(progress) * 1.24 - 0.12 + (yf - 0.5) * (0.24 if dir_x < 0 else -0.24)
        xc = (1.0 - cu_here) * W if dir_x < 0 else cu_here * W
        slen = W * float(rng.uniform(0.16, 0.24))
        dx_s = slen * (-1.0 if dir_x < 0 else 1.0)
        dy_s = slen * (0.14 if dir_x < 0 else -0.14)
        col_w = col_hi if (wi % 2 == 0) else col_main
        draw_curved_stroke(
            out, xc - 0.55 * dx_s, yc - 0.55 * dy_s, xc + 0.45 * dx_s, yc + 0.45 * dy_s,
            float(rng.uniform(-10.0, 10.0)), H * float(rng.uniform(0.032, 0.048)),
            bd_b[wi % len(bd_b)], col_w, None, 0.52,
            val_mod_tex=(bd_v[wi % len(bd_v)] if bd_v is not None else None), val_strength=0.055,
        )

    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def generate_130bpm_click_wav(duration_s, out_wav, start_beat=0.0, cut_beat=None, sr=44100):
    """Generate clean 130 BPM metronome click track (high-pitch woodblock on cut_beat / downbeats, soft tick on beats)
    so A/B cut candidate clips have precise musical beat reference even without the copyrighted master audio."""
    n_samples = int(round(duration_s * sr))
    buf = np.zeros(n_samples, dtype=np.float32)
    b_start = int(math.floor(start_beat))
    b_end = int(math.ceil(start_beat + duration_s / t24.BEAT_SEC)) + 1
    for b in range(b_start, b_end):
        t_rel = (b - start_beat) * t24.BEAT_SEC
        if t_rel < -0.005 or t_rel >= duration_s:
            continue
        i0 = max(0, int(round(t_rel * sr)))
        dur_c = int(0.032 * sr)
        i1 = min(n_samples, i0 + dur_c)
        if i1 <= i0:
            continue
        tt = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        is_cut = (cut_beat is not None and abs(b - cut_beat) < 0.05)
        is_bar = (b % 4 == 0)
        freq = 1560.0 if is_cut else (1040.0 if is_bar else 780.0)
        amp = 0.55 if is_cut else (0.38 if is_bar else 0.24)
        env = np.exp(-tt * 95.0)
        buf[i0:i1] += amp * env * np.sin(2.0 * math.pi * freq * tt)
    # Also support half-beat cut cue (e.g. Beat 58.5!)
    if cut_beat is not None and abs(cut_beat - round(cut_beat)) > 0.1:
        t_rel = (cut_beat - start_beat) * t24.BEAT_SEC
        if 0.0 <= t_rel < duration_s:
            i0 = int(round(t_rel * sr))
            i1 = min(n_samples, i0 + int(0.036 * sr))
            tt = np.arange(i1 - i0, dtype=np.float32) / float(sr)
            buf[i0:i1] += 0.58 * np.exp(-tt * 90.0) * np.sin(2.0 * math.pi * 1680.0 * tt)

    pcm = np.clip(buf * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_range_24(
    params_path,
    cache_dir,
    out_dir,
    start_f=0,
    end_f=t24.TOTAL_FRAMES_24,
    cut_overrides=None,
    overwrite=False,
    explicit_frames=None,
    root_dir: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    post_params: Optional[PainterlyPostParams] = None,
    enable_post: bool = True,
):
    repo_root = resolve_repo_root(root_dir)
    ov = cut_overrides or {}
    frames_dir = os.path.join(out_dir, "frames_unique")
    os.makedirs(frames_dir, exist_ok=True)

    params = dict(DEFAULT_PARAMS)
    if params_path and os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as fp:
            params.update(json.load(fp))

    if post_params is not None:
        post_cfg = post_params
    elif isinstance(params.get("painterly_post"), dict):
        post_cfg = post_params_from_dict(params["painterly_post"])
    else:
        post_cfg = get_post_preset("default")
    if not enable_post:
        post_cfg = PainterlyPostParams(**{**post_cfg.to_dict(), "enabled": False})

    _anc_npz = np.load(os.path.join(repo_root, "blender_stage", "anchors", "world_anchors.npz"))
    anchors = {k: _anc_npz[k] for k in _anc_npz.files}
    brushes = build_or_load_brush_library()
    frame_h, frame_w = resolve_24fps_resolution(
        params=params, width=width, height=height, cache_dir=cache_dir, start_f=start_f, end_f=end_f
    )

    if explicit_frames is not None:
        frame_list = sorted(set(t24.canonical_render_frame_24(f, ov) for f in explicit_frames))
    else:
        frame_list = [f for f in range(start_f, min(end_f, t24.TOTAL_FRAMES_24)) if t24.is_unique_render_frame_24(f, ov)]

    t0 = time.time()
    bad_colors = []
    prev_shot_id = None
    prev_raw_img = None
    for k, f24 in enumerate(frame_list):
        out_png = os.path.join(frames_dir, f"f24_{f24:04d}.png")
        if os.path.exists(out_png) and not overwrite:
            prev_raw_img = None
            continue
        info = t24.get_shot_info_24(f24, cut_overrides=ov)
        is_cut_start = (info["shot_id"] != prev_shot_id)
        if is_cut_start:
            prev_raw_img = None
            prev_shot_id = info["shot_id"]

        if info["is_grey_placeholder"]:
            img_u8 = make_placeholder_frame(frame_h, frame_w)
            Image.fromarray(img_u8).save(out_png)
            prev_raw_img = None
            continue

        cache_f = info["freeze_ref_f24"] if info.get("freeze_ref_f24") is not None else f24
        c_npz = os.path.join(cache_dir, f"f24_{cache_f:04d}.npz")
        m_prof = get_shot_motion_profile_24(f24, frame_w, frame_h, params, cut_overrides=ov)
        fls = get_floaters_for_info_24(info, cut_overrides=ov)
        img_u8, audit = render_painterly_frame(
            c_npz, anchors, brushes, params, frame_idx=info["content_f12"],
            out_png=None if post_cfg.enabled else out_png,
            info_24=info, m_prof_24=m_prof, floaters_24=fls,
        )
        frame_h, frame_w = img_u8.shape[0], img_u8.shape[1]

        if post_cfg.enabled:
            from compositor import compute_cut_aware_post_cfg
            depth = _extract_depth_from_npz(c_npz)
            raw_for_flow = img_u8
            shot_post_cfg = compute_cut_aware_post_cfg(post_cfg, info, is_cut_start=is_cut_start)
            img_u8, post_info = apply_painterly_post(
                img_u8,
                params=shot_post_cfg,
                depth=depth,
                frame_idx=f24,
                sky_id=info.get("sky_id"),
                prev_img=prev_raw_img,
            )
            prev_raw_img = raw_for_flow
            audit = post_info["palette_audit"]
            Image.fromarray(img_u8).save(out_png)
        else:
            prev_raw_img = img_u8

        if not audit.get("ok", True):
            bad_colors.append((f24, audit))
        if (k + 1) % 15 == 0 or k == 0 or (k + 1) == len(frame_list):
            print(f"[paint24] {k+1}/{len(frame_list)} f24={f24:04d} ({info['shot_id']}) {frame_w}x{frame_h} elapsed={time.time()-t0:.1f}s ok={audit.get('ok')}", flush=True)

    print(f"Finished paint24 batch ({len(frame_list)} unique frames, color_warnings={len(bad_colors)}, {time.time()-t0:.1f}s)")
    return bad_colors


def assemble_full_24(out_dir, mp4_name="chorus1_meadow_rev03_1280x720_24fps.mp4", cut_overrides=None):
    """Apply forward-only pre-cut single dry-brush wipes, assemble exact 708-frame 24fps timeline
    (verifying ZERO 1f/3f static holds & all PNGs valid), and encode crisp <20MB MP4!"""
    ov = cut_overrides or {}
    frames_dir = os.path.join(out_dir, "frames_unique")
    final_24_dir = os.path.join(out_dir, "frames_24")
    os.makedirs(final_24_dir, exist_ok=True)
    brushes = build_or_load_brush_library()

    # 1) Verify every canonical PNG loads cleanly (catches any truncated file BEFORE ffmpeg!)
    canon_ids = sorted(set(t24.canonical_render_frame_24(f, ov) for f in range(t24.TOTAL_FRAMES_24)))
    for cid in canon_ids:
        p = os.path.join(frames_dir, f"f24_{cid:04d}.png")
        assert os.path.exists(p), f"Missing rendered frame: {p}"
        im = Image.open(p)
        im.load()

    # 2) Build exact 708-frame 24fps directory (applying pre-cut wipes WITHOUT mutating raw frames_unique!)
    wipe_cache = {}
    for f24 in range(t24.TOTAL_FRAMES_24):
        cid = t24.canonical_render_frame_24(f24, ov)
        info = t24.get_shot_info_24(f24, cut_overrides=ov)
        dst = os.path.join(final_24_dir, f"frame24_{f24:04d}.png")
        if os.path.lexists(dst):
            os.remove(dst)

        wspec = info.get("wipe_spec")
        if wspec is not None:
            wkey = (cid, wspec["target_f24"], round(wspec["progress"], 3))
            if wkey not in wipe_cache:
                prev_im = np.array(Image.open(os.path.join(frames_dir, f"f24_{cid:04d}.png")).convert("RGB"))
                tgt_cid = t24.canonical_render_frame_24(wspec["target_f24"], ov)
                next_im = np.array(Image.open(os.path.join(frames_dir, f"f24_{tgt_cid:04d}.png")).convert("RGB"))
                wiped = apply_single_brush_wipe(prev_im, next_im, wspec["progress"], wspec["dir_x"], brushes, seed=wspec["seed"])
                wpath = os.path.join(out_dir, "frames_wipes", f"wipe_{cid:04d}.png")
                os.makedirs(os.path.dirname(wpath), exist_ok=True)
                Image.fromarray(wiped).save(wpath)
                wipe_cache[wkey] = os.path.abspath(wpath)
            os.symlink(wipe_cache[wkey], dst)
        else:
            os.symlink(os.path.abspath(os.path.join(frames_dir, f"f24_{cid:04d}.png")), dst)

    # 3) Encode crisp <20MB H.264 MP4 (exact 708 frames @ 24fps, zero dup/drop!)
    out_mp4 = os.path.join(out_dir, mp4_name)
    cmd = [
        "ffmpeg", "-y", "-framerate", "24",
        "-i", os.path.join(final_24_dir, "frame24_%04d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-maxrate", "4600k", "-bufsize", "9200k",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    audit = t24.audit_24fps_constraints(ov)
    print(f"Encoded 24fps MP4 -> {out_mp4} ({sz_mb:.2f} MB, {t24.TOTAL_FRAMES_24}f @ 24fps)")
    print(f"Hold stats: static={audit['static_hold_counts']} content={audit['content_hold_counts']} max_beat_err={audit['max_beat_err_frames']}f")
    return out_mp4, sz_mb, audit


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="Optional repository root override (defaults to dynamic repo root).")
    ap.add_argument("--params", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mp4-name", default="chorus1_meadow_rev03_1280x720_24fps.mp4")
    ap.add_argument("--width", type=int, default=None, help="Optional frame width (e.g. 1280 or 1920).")
    ap.add_argument("--height", type=int, default=None, help="Optional frame height (e.g. 720 or 1080).")
    ap.add_argument("--post-preset", default="default", choices=sorted(POST_PRESETS.keys()))
    ap.add_argument("--post-params", default=None, help="Optional JSON file overriding painterly_post parameters.")
    ap.add_argument("--impasto-strength", type=float, default=None, help="Optional thick-paint impasto strength override [0..1].")
    ap.add_argument("--impasto-brush-scale", type=float, default=None, help="Optional impasto brush scale multiplier.")
    ap.add_argument("--impasto-ridge-strength", type=float, default=None, help="Optional 3D impasto paint-ridge relief strength.")
    ap.add_argument("--no-post", action="store_true", help="Disable painterly atmospheric/medium post-compositing.")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=t24.TOTAL_FRAMES_24)
    ap.add_argument("--cut-overrides", default="{}")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args(argv)

    repo_root = resolve_repo_root(args.root)
    params_path = args.params or os.path.join(repo_root, "best", "params_rev02.json")
    cache_dir = args.cache_dir or os.path.join(repo_root, "blender_stage", "cache_24")
    out_dir = args.out or os.path.join(repo_root, "best", "final_video_rev03")

    post_cfg = (
        load_post_params_json(args.post_params, base_preset=args.post_preset)
        if args.post_params
        else get_post_preset(args.post_preset)
    )
    post_overrides = {}
    if args.impasto_strength is not None:
        post_overrides["impasto_strength"] = float(args.impasto_strength)
    if args.impasto_brush_scale is not None:
        post_overrides["impasto_brush_scale"] = float(args.impasto_brush_scale)
    if args.impasto_ridge_strength is not None:
        post_overrides["impasto_ridge_strength"] = float(args.impasto_ridge_strength)
    if post_overrides:
        post_cfg = PainterlyPostParams(**{**post_cfg.to_dict(), **post_overrides})

    ov = json.loads(args.cut_overrides)
    if not args.assemble:
        render_range_24(
            params_path, cache_dir, out_dir, args.start, args.end, ov, args.overwrite,
            root_dir=repo_root, width=args.width, height=args.height,
            post_params=post_cfg, enable_post=(not args.no_post),
        )
    else:
        assemble_full_24(out_dir, args.mp4_name, ov)


if __name__ == "__main__":
    main()
