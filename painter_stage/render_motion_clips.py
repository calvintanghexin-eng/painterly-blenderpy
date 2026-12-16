#!/usr/bin/env python3
"""Reproducible Before-vs-After Animated Dynamic Comparison Clip Renderer (24fps MP4 + Inline GIF).

Renders side-by-side BEFORE (baseline git ref, e.g. `main`) vs AFTER (current branch) animated
comparison clips at native 24fps for the 4 key dynamic sequences:
  1. 05-01a -> 05-01b (f24=0..65,   66f, 2.75s @ 24fps) — opening lofted sky -> surging grass -> high-speed meadow skim
  2. 05-02            (f24=88..131, 44f, 1.83s @ 24fps) — rolling sky fast whip launch -> ease-out -> grass whip lag
  3. 05-05a           (f24=440..515, 76f, 3.17s @ 24fps) — nocturnal upward grass + curved S-arc floaters + 3D petals
  4. 05-06a -> 05-06e (f24=600..695, 96f, 4.00s @ 24fps) — rising cobalt ink dry-brush trails -> frozen hold micro-boil

Outputs per clip:
  - 24fps H.264 MP4 (`libx264`, `yuv420p`, `+faststart`) via PyAV
  - Palette-optimized inline-playable animated GIF (`palettegen`/`paletteuse` via PyAV)
  - Combined 4-shot 24fps reel (`track2_before_vs_after_reel_24fps.mp4`)
  - Temporal self-review metrics JSON (`temporal_analysis.json`)

Usage:
    python3 painter_stage/render_motion_clips.py --out /tmp/motion_clips
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.environ.get("PAINTERLY_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CLIPS = [
    {
        "key": "05_01a_01b",
        "filename": "clip_01_05_01a_01b_opening",
        "title": "05-01a -> 05-01b: Opening Sky Dive & High-Speed Meadow Skim",
        "f_start": 0,
        "f_end": 65,
        "gif_fps": 12,  # native 12fps on-twos -> exact temporal fidelity at half GIF size
    },
    {
        "key": "05_02",
        "filename": "clip_02_05_02_rolling_sky",
        "title": "05-02: Rolling Sky Whip Launch -> Ease-Out & Grass Whip Lag",
        "f_start": 88,
        "f_end": 131,
        "gif_fps": 12,  # native 12fps on-twos
    },
    {
        "key": "05_05a",
        "filename": "clip_03_05_05a_floaters_grass",
        "title": "05-05a: Nocturnal Framing Grass, Curved S-Arcs & 3D Petals",
        "f_start": 440,
        "f_end": 515,
        "gif_fps": 12,  # native 12fps on-twos
    },
    {
        "key": "05_06a_06e",
        "filename": "clip_04_05_06a_06e_night_finale",
        "title": "05-06a -> 05-06e: Rising Cobalt Dry-Brush -> Frozen Micro-Boil",
        "f_start": 600,
        "f_end": 695,
        "gif_fps": 24,  # 05-06a is native 24fps on-ones!
    },
]


def _project_pt(pt, cam, W, H):
    rel = pt - cam["pos"]
    pc = rel @ cam["R"]
    z = float(-pc[2])
    f_px = (cam["focal_mm"] / cam["sensor_width_mm"]) * float(W)
    if z < 0.05:
        return None
    sx = 0.5 * W + (float(pc[0]) * f_px) / z
    sy = 0.5 * H - (float(pc[1]) * f_px) / z
    return sx, sy, z, f_px


def _draw_floaters_worker(canv, fls, cam, sky, brushes, W, H, shot, b_state, se, pal,
                          is_baseline=False, special_mode=None, b_pos_px=None):
    """Draw floaters faithfully matching either baseline (`main`) or Track 2 (`current`) stroke_engine.py."""
    s = float(H) / 720.0
    broad_b = brushes.get("broad_drag", brushes["flat"])
    broad_v = brushes.get("broad_drag_val")
    ink_vars = brushes.get("ink_var")
    pet_vars = brushes.get("petal_var")
    pet_tint_k = (0.22 if shot == "F6" else 0.10) * float(sky["ambient_mix"])
    pet_col = (pal.FLOWER_WHITE * (1.0 - pet_tint_k) + sky["cloud_light"] * pet_tint_k).astype(np.float32)
    pet_shad = (pal.FLOWER_CORE * (1.0 - 0.14 * float(sky["ambient_mix"])) + sky["cloud_dark"] * (0.14 * float(sky["ambient_mix"]))).astype(np.float32)
    if b_pos_px is None:
        b_pos_px = (0.0014 * H) if is_baseline else min(1.25 * s, 0.9 * s)

    recs = []
    for fl in fls:
        pr = _project_pt(fl["pos_curr"], cam, W=W, H=H)
        if pr is None:
            continue
        sx, sy, z, f_px = pr
        if sx < -0.22 * W or sx > 1.22 * W or sy < -0.22 * H or sy > 1.22 * H:
            continue
        pr_p = _project_pt(fl["pos_prev"], cam, W=W, H=H)
        dvx = (sx - pr_p[0]) if pr_p is not None else 0.0
        dvy = (sy - pr_p[1]) if pr_p is not None else 0.0
        vboost = float(fl.get("vel_boost", 1.0))
        recs.append((z, fl, sx, sy, dvx * vboost, dvy * vboost, f_px))

    recs.sort(key=lambda r: (1 if r[1]["kind"] == "petal" else 0, -r[0]))
    for z, fl, sx, sy, dvx, dvy, f_px in recs:
        fid_h = int(fl["id"])
        rng_fl = np.random.default_rng(fid_h + b_state * 997)
        sx += float(rng_fl.uniform(-1.0, 1.0)) * b_pos_px * 1.15
        sy += float(rng_fl.uniform(-1.0, 1.0)) * b_pos_px * 1.15

        is_mac = bool(fl.get("is_macro", False))
        rad = float(fl["size_m"]) * f_px / max(z, 0.08)
        if is_mac:
            rad = float(np.clip(rad, 0.10 * H, 0.26 * H))
        elif shot == "F6" and fl["kind"] == "ink":
            rad = float(np.clip(rad * 1.18, 7.6 * s, 0.052 * H))
        elif shot == "F6" and fl["kind"] == "petal":
            rad = float(np.clip(rad, 6.5 * s, 0.036 * H))
        else:
            rad = float(np.clip(rad * (1.25 if fl["kind"] == "ink" else 1.0), 2.5 * s, 0.050 * H))

        bi = int(fl["brush_id"]) % 10
        vel_px = math.hypot(dvx, dvy)
        if fl["kind"] == "ink":
            c_b = pal.INK_NIGHT_CORE.astype(np.float32)
            c_r = pal.INK_NIGHT_RIM.astype(np.float32)
            if is_mac and shot == "F6":
                # Crisp wet-on-dry bottled-ink macro blotch (05-06b / 05-06c)
                r_mac = rad * (1.02 if special_mode == "f6_ink_macro" else 0.72)
                se.draw_stamp(
                    canv, sx, sy, r_mac * 1.04, r_mac * 0.94, fl["rot_rad"],
                    brushes["ink_alpha"][bi], c_b,
                    edge_tex=brushes["ink_edge"][bi], col_edge=c_r, alpha_scale=0.96,
                    val_tex=(ink_vars[bi] if ink_vars is not None else None), val_strength=0.36,
                )
                continue

            if shot == "F6" and vel_px > 0.35 * s:
                ux_b, uy_b = -dvx / (vel_px + 1e-5), -dvy / (vel_px + 1e-5)
                ang_s = math.atan2(uy_b, ux_b)
                v_boost_s = float(fl.get("vel_boost", 1.0))
                rx_s = float(np.clip(rad * (0.42 + 0.64 * v_boost_s) + vel_px * 0.05, rad * 0.44, rad * 1.24))
                ry_s = rad * (0.60 if is_baseline else 0.64)
                alp_t = float(np.clip(0.40 + 0.28 * v_boost_s, 0.34, 0.68))
                tail_col = (0.80 * c_b + 0.20 * c_r).astype(np.float32)
                se.draw_stamp(
                    canv, sx + 0.66 * rx_s * ux_b, sy + 0.66 * rx_s * uy_b, rx_s, ry_s, ang_s,
                    broad_b[bi], tail_col, edge_tex=None, col_edge=None, alpha_scale=alp_t,
                    val_tex=(broad_v[bi] if broad_v is not None else None), val_strength=0.24,
                )
                if is_baseline:
                    i_rng = np.random.default_rng(fid_h * 19 + 3)
                    asp_i = float(i_rng.uniform(0.90, 1.12))
                    rx_h, ry_h, ang_h = rad * asp_i, rad / asp_i, fl["rot_rad"]
                else:
                    i_rng = np.random.default_rng(fid_h * 19 + 3)
                    asp_vel = float(np.clip(1.06 + 0.013 * vel_px / max(s, 1e-4), 1.06, 1.20))
                    ang_h = math.atan2(dvy, dvx) + float(i_rng.uniform(-0.24, 0.24))
                    rx_h, ry_h = rad * asp_vel, rad / math.sqrt(asp_vel)
            elif (not is_baseline) and shot == "F5" and vel_px > 0.35 * s:
                ux_b, uy_b = -dvx / (vel_px + 1e-5), -dvy / (vel_px + 1e-5)
                ang_s = math.atan2(uy_b, ux_b)
                rx_s = float(np.clip(rad * (0.48 + 0.045 * vel_px / max(s, 1e-4)), rad * 0.48, rad * 1.06))
                ry_s = rad * 0.68
                tail_col = (0.80 * c_b + 0.20 * c_r).astype(np.float32)
                se.draw_stamp(
                    canv, sx + 0.56 * rx_s * ux_b, sy + 0.56 * rx_s * uy_b, rx_s, ry_s, ang_s,
                    broad_b[bi], tail_col, edge_tex=None, col_edge=None, alpha_scale=0.44,
                    val_tex=(broad_v[bi] if broad_v is not None else None), val_strength=0.24,
                )
                i_rng = np.random.default_rng(fid_h * 19 + 3)
                asp_vel = float(np.clip(1.06 + 0.013 * vel_px / max(s, 1e-4), 1.06, 1.20))
                ang_h = math.atan2(dvy, dvx) + float(i_rng.uniform(-0.24, 0.24))
                rx_h, ry_h = rad * asp_vel, rad / math.sqrt(asp_vel)
            else:
                rx_h, ry_h, ang_h = rad, rad, fl["rot_rad"]

            se.draw_stamp(
                canv, sx, sy, rx_h, ry_h, ang_h, brushes["ink_alpha"][bi], c_b,
                edge_tex=brushes["ink_edge"][bi], col_edge=c_r, alpha_scale=0.95,
                val_tex=(ink_vars[bi] if ink_vars is not None else None), val_strength=0.34,
            )
        else:
            p_rng = np.random.default_rng(fid_h * 31 + 7)
            p_len_mul = float(p_rng.uniform(1.18, 1.85))
            p_sz_jit = float(p_rng.uniform(0.78, 1.34))
            rx_p = rad * p_len_mul * p_sz_jit
            if is_baseline:
                ry_p = rad * 0.68 * p_sz_jit
                pet_col_t = pet_col
            else:
                tumble_s = float(np.clip(fl.get("tumble_scale", 0.68), 0.40, 0.88))
                ry_p = rx_p * tumble_s
                t_lit = float(np.clip((tumble_s - 0.40) / 0.48, 0.0, 1.0))
                pet_col_t = (pet_col * (0.90 + 0.10 * t_lit) + pet_shad * (0.10 * (1.0 - t_lit))).astype(np.float32)
            se.draw_stamp(
                canv, sx, sy, rx_p, ry_p, fl["rot_rad"], brushes["petal"][bi], pet_col_t,
                edge_tex=None, col_edge=pet_shad, alpha_scale=0.98,
                val_tex=(pet_vars[bi] if pet_vars is not None else None), val_strength=0.08,
            )


def _run_worker(repo_root: str, mode: str, out_dir: str, W: int, H: int, clip_keys: list):
    """Isolated worker subprocess that imports modules strictly from `repo_root` and writes per-frame PNGs."""
    os.environ["PAINTERLY_ROOT"] = repo_root
    sys.path.insert(0, os.path.join(repo_root, "blender_stage"))
    sys.path.insert(0, os.path.join(repo_root, "painter_stage"))

    import timeline_24fps as t24
    import palette as pal
    import wind_and_floaters as wf
    import stroke_engine as se
    from brushes import build_or_load_brush_library
    from upward_grass_and_props import draw_upward_framing_grass
    from yuasa_opening import render_yuasa_opening_canvas
    from yuasa_rolling_sky import render_rolling_sky_canvas

    is_baseline = (mode == "baseline")
    brushes = build_or_load_brush_library()
    params = dict(se.DEFAULT_PARAMS)
    sky1 = pal.get_sky(1)
    os.makedirs(out_dir, exist_ok=True)

    def _get_boil_state(info, f24_idx):
        step = int(info.get("content_f12", f24_idx // 2)) // 2
        if is_baseline or not hasattr(se, "reciprocating_boil_state"):
            return step % 3
        return se.reciprocating_boil_state(step)

    def _finish_frame(canv, info, f24_idx):
        b_st = _get_boil_state(info, f24_idx)
        return se._finish_and_save_canvas(canv, H, W, b_st, params, False, int(info.get("content_f12", f24_idx // 2)), out_png=None)

    selected = [c for c in CLIPS if c["key"] in clip_keys]
    for clip in selected:
        cdir = os.path.join(out_dir, clip["key"])
        os.makedirs(cdir, exist_ok=True)
        cache_u8 = {}
        t0 = time.time()

        for f24 in range(clip["f_start"], clip["f_end"] + 1):
            info = t24.get_shot_info_24(f24)
            sid = info["shot_id"]
            smode = info.get("special_mode")
            b_st = _get_boil_state(info, f24)

            # Determine exact cache key so identical held frames (on-twos) are not wastefully re-rendered
            if sid in ("05-01a", "05-01b"):
                ckey = (sid, (f24 - (0 if sid == "05-01a" else 22)) // 2, b_st)
            elif sid == "05-02":
                ckey = (sid, int(np.clip((f24 - 88) // 2, 0, 21)), b_st)
            elif sid == "05-05a":
                ckey = (sid, int(info["content_f12"]), b_st)
            elif info.get("is_grey_placeholder"):
                ckey = ("grey",)
            elif smode == "f6_freeze":
                ckey = ("f6_freeze", int(info.get("freeze_ref_f24", 647)), b_st)
            elif smode in ("f6_ink_macro", "f6_tip_macro"):
                ckey = (smode, int(info["content_f12"]), b_st)
            else:
                ckey = (sid, f24, b_st)

            if ckey in cache_u8:
                img_u8 = cache_u8[ckey]
            else:
                if sid in ("05-01a", "05-01b"):
                    canv = render_yuasa_opening_canvas(W, H, sky1, brushes, sid, f24, se.draw_curved_stroke, se.draw_stamp)
                    img_u8, _ = _finish_frame(canv, info, f24)
                elif sid == "05-02":
                    canv = render_rolling_sky_canvas(W, H, sky1, brushes, f24, se.draw_curved_stroke, se._sample_bilinear)
                    img_u8, _ = _finish_frame(canv, info, f24)
                elif sid == "05-05a":
                    cam = t24.get_camera_pose_24(f24)
                    sky_f5 = pal.blend_skies(info["sky_a"], info["sky_b"], info["sky_blend"])
                    canv = se.build_sky_background(H, W, cam["R"], cam["focal_mm"], cam["sensor_width_mm"], sky_f5)
                    fls = wf.get_floaters_for_info_24(info)
                    _draw_floaters_worker(canv, fls, cam, sky_f5, brushes, W, H, "F5", b_st, se, pal, is_baseline=is_baseline)
                    draw_upward_framing_grass(canv, W, H, sky_f5, brushes, info["content_f12"], "F5",
                                              sample_bilinear_fn=se._sample_bilinear)
                    img_u8, _ = _finish_frame(canv, info, f24)
                elif info.get("is_grey_placeholder"):
                    img_u8 = np.zeros((H, W, 3), dtype=np.uint8)
                    img_u8[:, :, 0] = 82
                    img_u8[:, :, 1] = 87
                    img_u8[:, :, 2] = 99
                else:
                    # 05-06a, 05-06b, 05-06c, 05-06e
                    cam_f = int(info["freeze_ref_f24"]) if info.get("freeze_ref_f24") is not None else f24
                    cam = t24.get_camera_pose_24(cam_f)
                    sky_f6 = pal.blend_skies(info["sky_a"], info["sky_b"], info["sky_blend"])
                    canv = se.build_sky_background(H, W, cam["R"], cam["focal_mm"], cam["sensor_width_mm"], sky_f6)
                    fls = wf.get_floaters_for_info_24(info)
                    _draw_floaters_worker(
                        canv, fls, cam, sky_f6, brushes, W, H, "F6", b_st, se, pal,
                        is_baseline=is_baseline, special_mode=smode,
                    )
                    img_u8, _ = _finish_frame(canv, info, f24)
                cache_u8[ckey] = img_u8

            Image.fromarray(img_u8).save(os.path.join(cdir, f"f24_{f24:04d}.png"))

        print(f"[worker:{mode}] {clip['key']} ({clip['f_end'] - clip['f_start'] + 1}f, {len(cache_u8)} unique) in {time.time() - t0:.1f}s", flush=True)


def _prepare_baseline_checkout(repo_root: str, baseline_ref: str, target_dir: str):
    """Extract `baseline_ref` cleanly into `target_dir` and patch hardcoded ROOT paths in the temp copy only."""
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    p1 = subprocess.Popen(["git", "archive", baseline_ref], cwd=repo_root, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-x", "-C", target_dir], stdin=p1.stdout)
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"git archive {baseline_ref} failed (rc1={rc1}, rc2={rc2})")

    # Patch hardcoded ROOT in temporary baseline copy so it runs cleanly in any checkout
    old_root = 'ROOT = "/home/antigravity/chorus1_experiment"'
    new_root = 'ROOT = os.environ.get("PAINTERLY_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))'
    for rel in ("painter_stage/brushes.py", "painter_stage/stroke_engine.py",
                "painter_stage/compositor.py", "painter_stage/render_24fps.py"):
        fp = os.path.join(target_dir, rel)
        if os.path.exists(fp):
            with open(fp, "r", encoding="utf-8") as f:
                txt = f.read()
            if old_root in txt:
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(txt.replace(old_root, new_root))

    # Symlink brush cache from main repo if present so we don't rebuild identical brushes
    src_cache = os.path.join(repo_root, "painter_stage", "brushes_cache")
    dst_cache = os.path.join(target_dir, "painter_stage", "brushes_cache")
    if os.path.isdir(src_cache) and not os.path.exists(dst_cache):
        os.symlink(src_cache, dst_cache)


def _compose_side_by_side(left_u8: np.ndarray, right_u8: np.ndarray, f24: int,
                          shot_id: str, beat: float, clip_title: str, boil_note: str = "") -> np.ndarray:
    """Compose crisp side-by-side frame with 32px top HUD bar and 2px center divider."""
    H, W, _ = left_u8.shape
    bar_h = 32
    out_w = W * 2
    out_h = H + bar_h
    canvas = Image.new("RGB", (out_w, out_h), (18, 22, 30))
    canvas.paste(Image.fromarray(left_u8), (0, bar_h))
    canvas.paste(Image.fromarray(right_u8), (W, bar_h))
    d = ImageDraw.Draw(canvas)

    # Top HUD bar
    d.rectangle([0, 0, out_w, bar_h], fill=(18, 22, 30))
    d.line([(0, bar_h - 1), (out_w, bar_h - 1)], fill=(64, 74, 92), width=1)
    # Left / Right badges placed at outer edges so center HUD never overlaps
    d.rectangle([8, 6, 134, 26], fill=(78, 52, 56))
    d.text((16, 10), "BEFORE (main)", fill=(244, 232, 228))
    d.rectangle([out_w - 150, 6, out_w - 8, 26], fill=(44, 82, 62))
    d.text((out_w - 142, 10), "AFTER (Track 2)", fill=(232, 246, 236))

    # Center shot / frame / timecode / beat HUD
    t_sec = f24 / 24.0
    hud = f"{shot_id} | f24={f24:03d} | t={t_sec:05.2f}s | Beat {beat:04.1f}"
    if boil_note:
        hud += f" | {boil_note}"
    tw = len(hud) * 6
    cx = max(144, min(out_w - 158 - tw, (out_w - tw) // 2))
    d.text((cx, 10), hud, fill=(236, 238, 232))

    # Subtle vertical center divider (below HUD bar so center text is completely unobstructed!)
    d.line([(W, bar_h), (W, out_h)], fill=(96, 108, 128), width=2)
    return np.asarray(canvas, dtype=np.uint8)


def _encode_mp4_pyav(frames_u8: list, out_mp4: str, fps: int = 24, crf: int = 20):
    """Encode 24fps H.264 MP4 (`yuv420p`, `+faststart`) via PyAV."""
    import av

    H, W, _ = frames_u8[0].shape
    container = av.open(out_mp4, mode="w", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=fps)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": str(crf), "preset": "medium"}

    for arr in frames_u8:
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def _encode_gif_pyav(frames_u8: list, out_gif: str, fps: int = 12, max_colors: int = 192):
    """Encode crisp, lightweight palette-optimized animated GIF using PyAV palettegen/paletteuse filtergraph."""
    import av

    H, W, _ = frames_u8[0].shape
    # Pass 1: build optimal global palette via palettegen
    g1 = av.filter.Graph()
    src1 = g1.add_buffer(width=W, height=H, format="rgb24", time_base=f"1/{fps}")
    pgen = g1.add("palettegen", f"max_colors={max_colors}:stats_mode=diff")
    sink1 = g1.add("buffersink")
    src1.link_to(pgen)
    pgen.link_to(sink1)
    g1.configure()

    for idx, arr in enumerate(frames_u8):
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        vf.pts = idx
        src1.push(vf)
    src1.push(None)
    palette_frame = sink1.pull()

    # Pass 2: apply paletteuse and mux animated GIF
    g2 = av.filter.Graph()
    src2 = g2.add_buffer(width=W, height=H, format="rgb24", time_base=f"1/{fps}")
    psrc = g2.add_buffer(width=palette_frame.width, height=palette_frame.height,
                         format=palette_frame.format.name, time_base="1/1")
    puse = g2.add("paletteuse", "dither=bayer:bayer_scale=3:diff_mode=rectangle")
    sink2 = g2.add("buffersink")
    src2.link_to(puse, 0, 0)
    psrc.link_to(puse, 0, 1)
    puse.link_to(sink2)
    g2.configure()

    palette_frame.pts = 0
    psrc.push(palette_frame)
    psrc.push(None)

    container = av.open(out_gif, mode="w", format="gif")
    stream = container.add_stream("gif", rate=fps)
    stream.width = W
    stream.height = H
    stream.pix_fmt = "pal8"

    for idx, arr in enumerate(frames_u8):
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        vf.pts = idx
        src2.push(vf)
        while True:
            try:
                out_f = sink2.pull()
            except Exception:
                break
            for pkt in stream.encode(out_f):
                container.mux(pkt)
    src2.push(None)
    while True:
        try:
            out_f = sink2.pull()
        except Exception:
            break
        for pkt in stream.encode(out_f):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def _make_title_card(W: int, H: int, text: str, subtext: str) -> np.ndarray:
    im = Image.new("RGB", (W, H), (22, 26, 36))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 24, W - 24, H - 24], outline=(82, 96, 118), width=2)
    tw = len(text) * 6
    sw = len(subtext) * 6
    d.text((max(36, (W - tw) // 2), H // 2 - 16), text, fill=(240, 240, 232))
    d.text((max(36, (W - sw) // 2), H // 2 + 8), subtext, fill=(168, 184, 206))
    return np.asarray(im, dtype=np.uint8)


def _analyze_temporal_clip(left_frames: list, right_frames: list, f24_list: list, shot_ids: list) -> dict:
    """Compute quantitative temporal smoothness & before-vs-after delta metrics for self-review."""
    def _diffs(frames):
        mad = []
        max_px = []
        for i in range(1, len(frames)):
            if shot_ids[i] != shot_ids[i - 1]:
                continue
            diff = np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            mad.append((f24_list[i], float(np.mean(diff))))
            max_px.append((f24_list[i], float(np.percentile(diff, 99.5))))
        return mad, max_px

    mad_l, p99_l = _diffs(left_frames)
    mad_r, p99_r = _diffs(right_frames)
    # Non-zero step MADs (for 12fps on-twos shots, every other frame is identical -> filter > 0.05)
    nz_l = [m for _, m in mad_l if m > 0.05]
    nz_r = [m for _, m in mad_r if m > 0.05]

    # Before-vs-after visual delta
    bva = [float(np.mean(np.abs(l.astype(np.float32) - r.astype(np.float32))))
           for l, r in zip(left_frames, right_frames)]

    # Top 3 largest same-shot temporal jumps in AFTER
    top_jumps_r = sorted(mad_r, key=lambda x: -x[1])[:5]
    return {
        "frame_count": len(f24_list),
        "before_mean_step_mad": round(float(np.mean(nz_l)) if nz_l else 0.0, 3),
        "after_mean_step_mad": round(float(np.mean(nz_r)) if nz_r else 0.0, 3),
        "before_max_step_mad": round(float(max(nz_l)) if nz_l else 0.0, 3),
        "after_max_step_mad": round(float(max(nz_r)) if nz_r else 0.0, 3),
        "before_vs_after_mean_mad": round(float(np.mean(bva)), 3),
        "before_vs_after_max_mad": round(float(np.max(bva)), 3),
        "after_top_step_jumps": [(int(f), round(v, 3)) for f, v in top_jumps_r],
    }


def render_before_vs_after_clips(out_dir: str, baseline_ref: str = "main",
                                 W: int = 480, H: int = 270, clip_keys: list = None,
                                 make_mp4: bool = True, make_gif: bool = True,
                                 make_reel: bool = True) -> dict:
    """End-to-end orchestrator: renders BEFORE (`baseline_ref`) and AFTER (current) in isolated
    subprocesses, composes side-by-side 24fps MP4s, combined reel, and palette-optimized GIFs."""
    os.makedirs(out_dir, exist_ok=True)
    if not clip_keys or "all" in clip_keys:
        clip_keys = [c["key"] for c in CLIPS]

    # Ensure timeline_24fps is importable for HUD metadata
    if os.path.join(ROOT, "blender_stage") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
    import timeline_24fps as t24

    tmp_base = tempfile.mkdtemp(prefix="painterly_clips_")
    baseline_dir = os.path.join(tmp_base, "baseline_repo")
    left_frames_root = os.path.join(tmp_base, "frames_before")
    right_frames_root = os.path.join(tmp_base, "frames_after")

    try:
        print(f"[clips] Extracting baseline `{baseline_ref}` into {baseline_dir}...", flush=True)
        _prepare_baseline_checkout(ROOT, baseline_ref, baseline_dir)

        script_path = os.path.abspath(__file__)
        keys_arg = ",".join(clip_keys)

        # Launch BEFORE and AFTER workers in parallel!
        cmd_left = [
            sys.executable, script_path,
            "--worker", "--mode", "baseline",
            "--repo-root", baseline_dir,
            "--out", left_frames_root,
            "--width", str(W), "--height", str(H),
            "--clips", keys_arg,
        ]
        cmd_right = [
            sys.executable, script_path,
            "--worker", "--mode", "current",
            "--repo-root", ROOT,
            "--out", right_frames_root,
            "--width", str(W), "--height", str(H),
            "--clips", keys_arg,
        ]
        print("[clips] Rendering BEFORE (main) and AFTER (Track 2) frames in parallel...", flush=True)
        p_left = subprocess.Popen(cmd_left)
        p_right = subprocess.Popen(cmd_right)
        rc_l = p_left.wait()
        rc_r = p_right.wait()
        if rc_l != 0 or rc_r != 0:
            raise RuntimeError(f"Worker failed: baseline rc={rc_l}, current rc={rc_r}")

        summary = {"clips": {}, "reel_mp4": None}
        reel_frames = []

        for clip in CLIPS:
            if clip["key"] not in clip_keys:
                continue
            l_frames, r_frames, sbs_frames, f24_list, sids = [], [], [], [], []
            for f24 in range(clip["f_start"], clip["f_end"] + 1):
                info = t24.get_shot_info_24(f24)
                lp = os.path.join(left_frames_root, clip["key"], f"f24_{f24:04d}.png")
                rp = os.path.join(right_frames_root, clip["key"], f"f24_{f24:04d}.png")
                l_arr = np.asarray(Image.open(lp).convert("RGB"), dtype=np.uint8)
                r_arr = np.asarray(Image.open(rp).convert("RGB"), dtype=np.uint8)
                boil_note = ""
                if info.get("special_mode") == "f6_freeze":
                    step = int(info.get("content_f12", f24 // 2)) // 2
                    boil_note = f"boil L:{step % 3} R:{(0, 1, 2, 1)[step % 4]}"
                sbs = _compose_side_by_side(
                    l_arr, r_arr, f24, info["shot_id"], float(info.get("global_beat", 0.0)), clip["title"], boil_note=boil_note
                )
                l_frames.append(l_arr)
                r_frames.append(r_arr)
                sbs_frames.append(sbs)
                f24_list.append(f24)
                sids.append(info["shot_id"])

            temporal = _analyze_temporal_clip(l_frames, r_frames, f24_list, sids)
            mp4_path = os.path.join(out_dir, f"{clip['filename']}.mp4")
            gif_path = os.path.join(out_dir, f"{clip['filename']}.gif")

            if make_mp4:
                _encode_mp4_pyav(sbs_frames, mp4_path, fps=24, crf=20)
            if make_gif:
                step_g = 2 if clip["gif_fps"] == 12 else 1
                gif_frames = sbs_frames[::step_g]
                max_cols = 128 if clip["gif_fps"] >= 24 else 160
                _encode_gif_pyav(gif_frames, gif_path, fps=clip["gif_fps"], max_colors=max_cols)

            mp4_mb = round(os.path.getsize(mp4_path) / (1024 * 1024), 2) if (make_mp4 and os.path.exists(mp4_path)) else 0.0
            gif_mb = round(os.path.getsize(gif_path) / (1024 * 1024), 2) if (make_gif and os.path.exists(gif_path)) else 0.0
            print(
                f"[clips] {clip['filename']}: {len(sbs_frames)}f | MP4={mp4_mb:.2f}MB | GIF={gif_mb:.2f}MB (@{clip['gif_fps']}fps) | "
                f"BvA_MAD={temporal['before_vs_after_mean_mad']}",
                flush=True,
            )

            summary["clips"][clip["key"]] = {
                "title": clip["title"],
                "f_start": clip["f_start"],
                "f_end": clip["f_end"],
                "mp4": mp4_path if make_mp4 else None,
                "mp4_mb": mp4_mb,
                "gif": gif_path if make_gif else None,
                "gif_mb": gif_mb,
                "gif_fps": clip["gif_fps"],
                "temporal": temporal,
            }

            if make_reel and make_mp4:
                card = _make_title_card(
                    sbs_frames[0].shape[1], sbs_frames[0].shape[0],
                    clip["title"],
                    f"BEFORE (main) vs AFTER (Track 2)  |  f24={clip['f_start']}..{clip['f_end']} @ 24fps",
                )
                reel_frames.extend([card] * 12)  # 0.5s title card
                reel_frames.extend(sbs_frames)

        if make_reel and make_mp4 and reel_frames:
            reel_path = os.path.join(out_dir, "track2_before_vs_after_reel_24fps.mp4")
            _encode_mp4_pyav(reel_frames, reel_path, fps=24, crf=20)
            summary["reel_mp4"] = reel_path
            summary["reel_mp4_mb"] = round(os.path.getsize(reel_path) / (1024 * 1024), 2)
            print(f"[clips] Combined reel: {reel_path} ({summary['reel_mp4_mb']:.2f}MB, {len(reel_frames)}f)", flush=True)

        with open(os.path.join(out_dir, "temporal_analysis.json"), "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2)
        return summary
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Render 24fps Before-vs-After animated comparison clips (MP4 + GIF).")
    ap.add_argument("--out", default="/tmp/motion_clips", help="Output directory for MP4s, GIFs, and temporal report")
    ap.add_argument("--baseline-ref", default="main", help="Git ref for BEFORE baseline (default: main)")
    ap.add_argument("--width", type=int, default=480, help="Per-side width in pixels (default: 480)")
    ap.add_argument("--height", type=int, default=270, help="Per-side height in pixels (default: 270)")
    ap.add_argument("--clips", default="all", help="Comma-separated clip keys or 'all'")
    ap.add_argument("--no-mp4", action="store_true", help="Skip MP4 encoding")
    ap.add_argument("--no-gif", action="store_true", help="Skip animated GIF encoding")
    ap.add_argument("--no-reel", action="store_true", help="Skip combined 4-shot MP4 reel")
    # Internal worker flags
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="current", help=argparse.SUPPRESS)
    ap.add_argument("--repo-root", default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args()

    clip_keys = [k.strip() for k in args.clips.split(",") if k.strip()]
    if args.worker:
        _run_worker(args.repo_root, args.mode, args.out, args.width, args.height, clip_keys)
        return

    res = render_before_vs_after_clips(
        out_dir=args.out,
        baseline_ref=args.baseline_ref,
        W=args.width,
        H=args.height,
        clip_keys=clip_keys,
        make_mp4=(not args.no_mp4),
        make_gif=(not args.no_gif),
        make_reel=(not args.no_reel),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
