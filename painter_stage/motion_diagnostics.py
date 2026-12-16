#!/usr/bin/env python3
"""Automated Motion-Quality & Visual Self-Review Diagnostic Suite.

Verifies all procedural animation, expressive timing, Section 2A particle, Case 25
momentum continuity, reciprocating micro-boil, and forbidden-color guardrails, and
optionally generates lightweight PNG motion strips & diagnostic plots for visual review.

Usage:
    python3 painter_stage/motion_diagnostics.py --out /tmp/motion_proof
"""
import argparse
import json
import math
import os
import sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.environ.get("PAINTERLY_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(ROOT, "blender_stage") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "blender_stage"))
if os.path.join(ROOT, "painter_stage") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "painter_stage"))

import terrain_math as tm
import timeline_24fps as t24
import palette as pal
import wind_and_floaters as wf
import stroke_engine as se
from brushes import build_or_load_brush_library
from upward_grass_and_props import draw_upward_framing_grass
from yuasa_opening import render_yuasa_opening_canvas
from yuasa_rolling_sky import render_rolling_sky_canvas


def audit_wind_physics() -> dict:
    """Verify deterministic traveling gust propagation, zero westward lean,
    depth-layered phase lag (fg -> mid -> bg), and flower-head follow-through lag.
    """
    xs = np.linspace(-25.0, 25.0, 81)
    ys = np.zeros_like(xs)

    # 1. Determinism check
    b1 = tm.wind_gust_layer_at(xs, ys, 14, "gale", layer="fg")
    b2 = tm.wind_gust_layer_at(xs, ys, 14, "gale", layer="fg")
    deterministic = bool(all(np.allclose(a, b) for a, b in zip(b1, b2)))

    # 2. Zero westward lean across all gale frames & layers
    min_bend_e = 999.0
    for f in range(0, 44, 4):
        for lyr in ("fg", "mid", "bg"):
            be, _, _, _ = tm.wind_gust_layer_at(xs, ys, f, "gale", layer=lyr)
            min_bend_e = min(min_bend_e, float(np.min(be)))

    # 3. Traveling gust wavefront propagation East (+X) and depth-layered phase lag
    # Sample a fixed meadow point (0, 0) across frames 0..40 and measure cross-correlation lag
    frames = np.arange(0, 44)
    t_fg = np.array([float(tm.wind_gust_layer_at(0.0, 0.0, int(f), "gale", layer="fg")[0]) for f in frames])
    t_mid = np.array([float(tm.wind_gust_layer_at(0.0, 0.0, int(f), "gale", layer="mid")[0]) for f in frames])
    t_bg = np.array([float(tm.wind_gust_layer_at(0.0, 0.0, int(f), "gale", layer="bg")[0]) for f in frames])
    t_head, _, t_nod, t_lag_delta = [], [], [], []
    for f in frames:
        he, hn, nz, ld = tm.secondary_follow_through_at(0.0, 0.0, int(f), "gale")
        t_head.append(float(he))
        t_nod.append(float(nz))
        t_lag_delta.append(float(ld))
    t_head = np.array(t_head)
    t_nod = np.array(t_nod)

    # Measure peak frame index of the first major gust crest for fg, mid, bg, and flower head
    pk_fg = int(np.argmax(t_fg[:24]))
    pk_mid = int(np.argmax(t_mid[:24]))
    pk_bg = int(np.argmax(t_bg[:24]))
    pk_head = int(np.argmax(t_head[:24]))

    # Spatial propagation check: gust crest at x = +4m arrives AFTER x = 0m
    t_x0 = np.array([float(tm.grass_wave_at(0.0, 0.0, int(f), "gale")[0]) for f in frames])
    t_x4 = np.array([float(tm.grass_wave_at(4.0, 0.0, int(f), "gale")[0]) for f in frames])
    pk_x0 = int(np.argmax(t_x0[:24]))
    pk_x4 = int(np.argmax(t_x4[:24]))

    ok = bool(
        deterministic
        and min_bend_e >= 0.24 - 1e-6
        and pk_fg <= pk_mid <= pk_bg
        and pk_head >= pk_mid
        and pk_x4 >= pk_x0
        and float(np.max(np.abs(t_lag_delta))) > 0.02
        and float(np.min(t_nod)) < 0.0
    )
    return {
        "deterministic": deterministic,
        "min_bend_e_gale": round(min_bend_e, 4),
        "crest_frame_fg": pk_fg,
        "crest_frame_mid": pk_mid,
        "crest_frame_bg": pk_bg,
        "crest_frame_flower_head": pk_head,
        "crest_frame_x0": pk_x0,
        "crest_frame_x4": pk_x4,
        "max_flower_lag_delta": round(float(np.max(np.abs(t_lag_delta))), 4),
        "min_flower_nod_z": round(float(np.min(t_nod)), 4),
        "series": {
            "fg": [round(v, 4) for v in t_fg[:30]],
            "mid": [round(v, 4) for v in t_mid[:30]],
            "bg": [round(v, 4) for v in t_bg[:30]],
            "flower_head": [round(v, 4) for v in t_head[:30]],
        },
        "ok": ok,
    }


def _project_pt(pt, cam, W=1280, H=720):
    rel = pt - cam["pos"]
    pc = rel @ cam["R"]
    z = float(-pc[2])
    f_px = (cam["focal_mm"] / cam["sensor_width_mm"]) * float(W)
    if z < 0.05:
        return None
    sx = 0.5 * W + (float(pc[0]) * f_px) / z
    sy = 0.5 * H - (float(pc[1]) * f_px) / z
    return sx, sy, z, f_px


def audit_particle_section_2a(W=1280, H=720) -> dict:
    """Verify docs/self_review_protocol.md Section 2A for 05-05a and 05-06a:
      - 0 mid-sky pop-ins (every particle enters from behind grass, below grass horizon, or screen edge)
      - 0 mid-air pop-outs / snap loops (exits strictly past screen border)
      - Max adjacent-frame displacement / diameter <= 3.0
      - 100% strictly upward motion (0 downward steps)
      - Smooth visible count progression
      - Organic curved lateral motion on 05-05a floaters
    """
    results = {}
    for label, f_start, f_end in [("05-05a", 354, 516), ("05-06a", 532, 648)]:
        tracks = {}
        counts = []
        birth_pts = []
        exit_pts = []
        for f24 in range(f_start, f_end):
            info = t24.get_shot_info_24(f24)
            cam = t24.get_camera_pose_24(f24)
            fls = wf.get_floaters_for_info_24(info)
            # Compute screen Y of horizon (pitch) for grass-birth validation on 05-06a
            fwd = -cam["R"][:, 2]
            pitch_rad = math.asin(float(np.clip(fwd[2], -1.0, 1.0)))
            f_px_cam = (cam["focal_mm"] / cam["sensor_width_mm"]) * float(W)
            y_horizon = 0.5 * H + f_px_cam * math.tan(pitch_rad)

            vis = 0
            for fl in fls:
                pr = _project_pt(fl["pos_curr"], cam, W=W, H=H)
                if pr is None:
                    continue
                sx, sy, z, f_px = pr
                rad = float(fl["size_m"]) * f_px / max(z, 0.08)
                in_scr = (-rad <= sx <= W + rad) and (-rad <= sy <= H + rad)
                if in_scr:
                    vis += 1
                    tracks.setdefault(fl["id"], []).append((
                        f24, sx, sy, rad,
                        bool(fl.get("behind_grass", False)),
                        bool(fl.get("born_in_grass", False)),
                        y_horizon,
                    ))
            counts.append(vis)

        max_ratio = 0.0
        downward_steps = 0
        mid_sky_births = 0
        mid_air_deaths = 0
        curved_tracks = 0

        for fid, pts in tracks.items():
            f0, x0, y0, r0, bg0, in_grass0, y_hor0 = pts[0]
            birth_pts.append((x0, y0, f0 == f_start))
            if f0 > f_start and not bg0:
                at_edge = (x0 <= 64 or x0 >= W - 64 or y0 <= 64 or y0 >= H - 64)
                below_grass_line = in_grass0 and (y0 >= y_hor0 + 20.0)
                if not (at_edge or below_grass_line):
                    mid_sky_births += 1

            fe, xe, ye, re, _, _, _ = pts[-1]
            exit_pts.append((xe, ye, fe == f_end - 1))
            if fe < f_end - 1:
                at_edge = (xe <= 64 or xe >= W - 64 or ye <= 64 or ye >= H - 64)
                if not at_edge:
                    mid_air_deaths += 1

            # Check lateral curvature (deviation from straight chord between first and last point)
            if len(pts) >= 8:
                xs_t = np.array([p[1] for p in pts])
                ys_t = np.array([p[2] for p in pts])
                t_u = np.linspace(0.0, 1.0, len(pts))
                chord_x = xs_t[0] + (xs_t[-1] - xs_t[0]) * t_u
                if float(np.max(np.abs(xs_t - chord_x))) > 1.2:
                    curved_tracks += 1

            for i in range(1, len(pts)):
                _, xa, ya, ra, _, _, _ = pts[i - 1]
                _, xb, yb, rb, _, _, _ = pts[i]
                disp = math.hypot(xb - xa, yb - ya)
                diam = max(2.0 * min(ra, rb), 1.0)
                max_ratio = max(max_ratio, disp / diam)
                if yb > ya + 0.5:
                    downward_steps += 1

        max_delta_cnt = max(abs(counts[i] - counts[i - 1]) for i in range(1, len(counts))) if len(counts) > 1 else 0
        ok = bool(
            mid_sky_births == 0
            and mid_air_deaths == 0
            and downward_steps == 0
            and max_ratio <= 3.0
            and curved_tracks >= 10
        )
        results[label] = {
            "total_tracks": len(tracks),
            "curved_tracks": curved_tracks,
            "count_min": int(min(counts)) if counts else 0,
            "count_max": int(max(counts)) if counts else 0,
            "max_delta_count": int(max_delta_cnt),
            "max_disp_over_diam": round(max_ratio, 3),
            "downward_steps": int(downward_steps),
            "mid_sky_births": int(mid_sky_births),
            "mid_air_deaths": int(mid_air_deaths),
            "counts": counts,
            "birth_pts": [(round(x, 1), round(y, 1), s0) for x, y, s0 in birth_pts],
            "exit_pts": [(round(x, 1), round(y, 1), e0) for x, y, e0 in exit_pts],
            "ok": ok,
        }
    return {
        "shots": results,
        "ok": all(v["ok"] for v in results.values()),
    }


def audit_timing_and_boil() -> dict:
    """Verify 24fps timeline constraints, Case 25 continuity, reciprocating 3-state micro-boil,
    and zero camera smear on static/freeze frames.
    """
    t_aud = t24.audit_24fps_constraints()
    c25 = t24.audit_case_25_continuity()

    # Check moving-on-1s shots angular speed <= 5.0 deg/frame
    ones_shots = [s[0] for s in t24.SHOTS_24 if s[4]]
    max_ones_rot = max(t_aud["max_rot_deg_by_shot"].get(sid, 0.0) for sid in ones_shots)

    # Check reciprocating 3-state boil sequence: 0 -> 1 -> 2 -> 1 -> 0 -> 1 -> 2 -> 1
    boil_seq = [se.reciprocating_boil_state(k) for k in range(8)]
    boil_ok = (boil_seq == [0, 1, 2, 1, 0, 1, 2, 1])

    # Check zero camera smear on static & freeze frames
    params = dict(se.DEFAULT_PARAMS)
    still_frames = [66, 78, 132, 138, 156, 276, 460, 664, 676]
    max_still_spd = 0.0
    for f24 in still_frames:
        prof = se.get_shot_motion_profile_24(f24, 1280, 720, params)
        max_still_spd = max(max_still_spd, float(prof["cam_spd_w"]))

    ok = bool(
        t_aud["max_beat_err_frames"] <= 1.0
        and t_aud["content_hold_counts"] == {2: 354}
        and set(t_aud["static_hold_counts"].keys()).issubset({2, 3})
        and max_ones_rot <= 5.0
        and c25["ok"]
        and boil_ok
        and max_still_spd == 0.0
    )
    return {
        "max_beat_err_frames": t_aud["max_beat_err_frames"],
        "max_ones_rot_deg": round(max_ones_rot, 3),
        "static_hold_counts": t_aud["static_hold_counts"],
        "content_hold_counts": t_aud["content_hold_counts"],
        "case_25": c25,
        "boil_sequence": boil_seq,
        "boil_reciprocating_ok": boil_ok,
        "max_still_cam_spd_w": max_still_spd,
        "ok": ok,
    }


def _make_labeled_strip(frames_u8, labels, out_png, cols=2):
    H, W, _ = frames_u8[0].shape
    rows = int(math.ceil(len(frames_u8) / float(cols)))
    sheet = Image.new("RGB", (W * cols, H * rows), (18, 22, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, (arr, txt) in enumerate(zip(frames_u8, labels)):
        im = Image.fromarray(arr)
        x0 = (idx % cols) * W
        y0 = (idx // cols) * H
        sheet.paste(im, (x0, y0))
        bw = min(W - 8, 7 * len(txt) + 12)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 4 + bw, y0 + 22], fill=(16, 20, 28))
        draw.text((x0 + 10, y0 + 7), txt, fill=(240, 240, 232))
    sheet.save(out_png)


def _render_diagnostic_charts(wind_res, part_res, out_png):
    """Render a lightweight PIL diagnostic dashboard showing:
      - Top-left: Depth-layered wind-gust wavefront & flower-head lag curves
      - Top-right: 05-05a & 05-06a frame-to-frame visible particle count curves
      - Bottom-left: 05-05a particle birth (green) & exit (cyan-free sky blue) map
      - Bottom-right: 05-06a particle birth (green) & exit (sky blue) map
    """
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (24, 28, 36))
    d = ImageDraw.Draw(img)

    panels = [
        (20, 20, 620, 345, "1. Wind Gust Wavefront & Depth-Layered Phase Lag (Gale)"),
        (660, 20, 1260, 345, "2. Section 2A Visible Particle Population Curves"),
        (20, 375, 620, 700, "3. 05-05a Mid-Shot Birth (Grn) / Exit (Blu) vs f_start/f_end (Grey)"),
        (660, 375, 1260, 700, "4. 05-06a Mid-Shot Birth (Grn) / Exit (Blu) vs f_start/f_end (Grey)"),
    ]
    for x0, y0, x1, y1, title in panels:
        d.rectangle([x0, y0, x1, y1], fill=(32, 37, 48), outline=(72, 82, 98), width=2)
        d.text((x0 + 10, y0 + 8), title, fill=(235, 235, 225))

    # Panel 1: Wind curves
    px0, py0, px1, py1 = 50, 55, 600, 320
    d.rectangle([px0, py0, px1, py1], outline=(90, 100, 118))
    series = wind_res["series"]
    colors = {
        "fg": (201, 212, 106),
        "mid": (156, 174, 76),
        "bg": (95, 120, 56),
        "flower_head": (241, 238, 228),
    }
    for k_idx, (name, vals) in enumerate(series.items()):
        pts = []
        for i, v in enumerate(vals):
            xx = px0 + (px1 - px0) * (i / max(len(vals) - 1, 1))
            yy = py1 - (py1 - py0) * float(np.clip((v - 0.2) / 0.95, 0.0, 1.0))
            pts.append((xx, yy))
        d.line(pts, fill=colors[name], width=3 if name != "bg" else 2)
        d.text((px0 + 10 + k_idx * 130, py0 + 6), name, fill=colors[name])

    # Panel 2: Particle count curves
    px0, py0, px1, py1 = 690, 55, 1240, 320
    d.rectangle([px0, py0, px1, py1], outline=(90, 100, 118))
    p_cols = {"05-05a": (241, 238, 228), "05-06a": (104, 148, 238)}
    for k_idx, (sname, sdata) in enumerate(part_res["shots"].items()):
        cnts = sdata["counts"]
        pts = []
        for i, c in enumerate(cnts):
            xx = px0 + (px1 - px0) * (i / max(len(cnts) - 1, 1))
            yy = py1 - (py1 - py0) * float(np.clip(c / 75.0, 0.0, 1.0))
            pts.append((xx, yy))
        d.line(pts, fill=p_cols[sname], width=3)
        lbl = f"{sname} (max d={sdata['max_delta_count']}, d/D={sdata['max_disp_over_diam']})"
        d.text((px0 + 10, py0 + 6 + k_idx * 18), lbl, fill=p_cols[sname])

    # Panels 3 & 4: Birth / Exit spatial scatter (distinguish mid-shot vs f_start/f_end!)
    for idx_p, (sname, (bx0, by0, bx1, by1)) in enumerate([
        ("05-05a", (50, 410, 590, 680)),
        ("05-06a", (690, 410, 1230, 680)),
    ]):
        d.rectangle([bx0, by0, bx1, by1], outline=(90, 100, 118))
        sdata = part_res["shots"][sname]
        # Draw already-present at f_start / still-visible at f_end first in muted grey
        for x, y, at_start in sdata["birth_pts"]:
            if not at_start:
                continue
            sx = bx0 + (bx1 - bx0) * float(np.clip(x / 1280.0, 0.0, 1.0))
            sy = by0 + (by1 - by0) * float(np.clip(y / 720.0, 0.0, 1.0))
            d.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(122, 130, 142))
        for x, y, at_end in sdata["exit_pts"]:
            if not at_end:
                continue
            sx = bx0 + (bx1 - bx0) * float(np.clip(x / 1280.0, 0.0, 1.0))
            sy = by0 + (by1 - by0) * float(np.clip(y / 720.0, 0.0, 1.0))
            d.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], outline=(112, 120, 134), width=1)
        # Draw mid-shot births (bright green) and mid-shot exits (bright blue) on top
        n_mid_b = 0
        n_mid_e = 0
        for x, y, at_start in sdata["birth_pts"]:
            if at_start:
                continue
            n_mid_b += 1
            sx = bx0 + (bx1 - bx0) * float(np.clip(x / 1280.0, 0.0, 1.0))
            sy = by0 + (by1 - by0) * float(np.clip(y / 720.0, 0.0, 1.0))
            d.ellipse([sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5], fill=(150, 214, 92))
        for x, y, at_end in sdata["exit_pts"]:
            if at_end:
                continue
            n_mid_e += 1
            sx = bx0 + (bx1 - bx0) * float(np.clip(x / 1280.0, 0.0, 1.0))
            sy = by0 + (by1 - by0) * float(np.clip(y / 720.0, 0.0, 1.0))
            d.ellipse([sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5], outline=(104, 162, 246), width=2)
        d.text(
            (bx0 + 8, by0 + 6),
            f"mid_sky_births={sdata['mid_sky_births']} mid_air_deaths={sdata['mid_air_deaths']} (mid B={n_mid_b}, E={n_mid_e})",
            fill=(230, 230, 220),
        )

    img.save(out_png)


def _draw_proof_floaters(canv, fls, cam, sky, brushes, W, H, shot, b_state=0):
    """Draw floaters in lightweight proof strips using the same 3D petal tumble foreshortening
    and velocity-aligned matte-cobalt dry-brush drag as stroke_engine.py."""
    s = float(H) / 720.0
    broad_b = brushes.get("broad_drag", brushes["flat"])
    broad_v = brushes.get("broad_drag_val")
    ink_vars = brushes.get("ink_var")
    pet_vars = brushes.get("petal_var")
    pet_tint_k = (0.22 if shot == "F6" else 0.10) * float(sky["ambient_mix"])
    pet_col = (pal.FLOWER_WHITE * (1.0 - pet_tint_k) + sky["cloud_light"] * pet_tint_k).astype(np.float32)
    pet_shad = (pal.FLOWER_CORE * (1.0 - 0.14 * float(sky["ambient_mix"])) + sky["cloud_dark"] * (0.14 * float(sky["ambient_mix"]))).astype(np.float32)
    b_pos_px = min(1.25 * s, 0.9 * s)

    recs = []
    for fl in fls:
        pr = _project_pt(fl["pos_curr"], cam, W=W, H=H)
        if pr is None:
            continue
        sx, sy, z, f_px = pr
        if sx < -0.2 * W or sx > 1.2 * W or sy < -0.2 * H or sy > 1.2 * H:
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
        rad = float(fl["size_m"]) * f_px / max(z, 0.08)
        if shot == "F6" and fl["kind"] == "ink":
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
            if vel_px > 0.35 * s:
                ux_b, uy_b = -dvx / (vel_px + 1e-5), -dvy / (vel_px + 1e-5)
                ang_s = math.atan2(uy_b, ux_b)
                v_boost_s = float(fl.get("vel_boost", 1.0))
                if shot == "F6":
                    rx_s = float(np.clip(rad * (0.42 + 0.64 * v_boost_s) + vel_px * 0.05, rad * 0.44, rad * 1.24))
                    ry_s = rad * 0.64
                    alp_t = float(np.clip(0.40 + 0.28 * v_boost_s, 0.34, 0.68))
                    off_k = 0.66
                else:
                    rx_s = float(np.clip(rad * (0.48 + 0.045 * vel_px / max(s, 1e-4)), rad * 0.48, rad * 1.06))
                    ry_s = rad * 0.68
                    alp_t = 0.44
                    off_k = 0.56
                tail_col = (0.80 * c_b + 0.20 * c_r).astype(np.float32)
                se.draw_stamp(
                    canv, sx + off_k * rx_s * ux_b, sy + off_k * rx_s * uy_b, rx_s, ry_s, ang_s,
                    broad_b[bi], tail_col, edge_tex=None, col_edge=None, alpha_scale=alp_t,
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
            tumble_s = float(np.clip(fl.get("tumble_scale", 0.68), 0.40, 0.88))
            rx_p = rad * p_len_mul * p_sz_jit
            ry_p = rx_p * tumble_s
            t_lit = float(np.clip((tumble_s - 0.40) / 0.48, 0.0, 1.0))
            pet_col_t = (pet_col * (0.90 + 0.10 * t_lit) + pet_shad * (0.10 * (1.0 - t_lit))).astype(np.float32)
            se.draw_stamp(
                canv, sx, sy, rx_p, ry_p, fl["rot_rad"], brushes["petal"][bi], pet_col_t,
                edge_tex=None, col_edge=pet_shad, alpha_scale=0.98,
                val_tex=(pet_vars[bi] if pet_vars is not None else None), val_strength=0.08,
            )


def render_visual_proofs(out_dir: str, wind_res: dict, part_res: dict, W: int = 640, H: int = 360) -> dict:
    """Render lightweight painterly motion strips through Pass D finishing & audit every frame for forbidden colors."""
    os.makedirs(out_dir, exist_ok=True)
    brushes = build_or_load_brush_library()
    params = dict(se.DEFAULT_PARAMS)
    sky1 = pal.get_sky(1)
    color_audits = {}

    def _finish_frame(canv, f24_idx):
        b_st = se.reciprocating_boil_state((f24_idx // 2) // 2)
        return se._finish_and_save_canvas(canv, H, W, b_st, params, False, f24_idx // 2, out_png=None)

    # 1. Opening 05-01a -> 05-01b kinetic strip
    f_open = []
    l_open = []
    for sid, f24, desc in [
        ("05-01a", 4, "05-01a f=4 (lofted sky + surging grass)"),
        ("05-01a", 20, "05-01a f=20 (49% H handoff surge)"),
        ("05-01b", 26, "05-01b f=26 (Act I low skim)"),
        ("05-01b", 64, "05-01b f=64 (Act III peak speed, Beat 6 cut)"),
    ]:
        canv = render_yuasa_opening_canvas(W, H, sky1, brushes, sid, f24, se.draw_curved_stroke, se.draw_stamp)
        img_u8, aud = _finish_frame(canv, f24)
        color_audits[f"{sid}_f{f24}"] = aud
        f_open.append(img_u8)
        l_open.append(desc)
    p_open = os.path.join(out_dir, "strip_05_01a_01b_opening.png")
    _make_labeled_strip(f_open, l_open, p_open, cols=2)

    # 2. Rolling sky 05-02 fast-to-slow ease-out strip
    f_roll = []
    l_roll = []
    for f24, desc in [
        (88, "05-02 f=88 (fast whip launch)"),
        (98, "05-02 f=98 (mid ease-out + grass lag)"),
        (112, "05-02 f=112 (trailing cloud settle)"),
        (128, "05-02 f=128 (dreamy coast into Beat 12)"),
    ]:
        canv = render_rolling_sky_canvas(W, H, sky1, brushes, f24, se.draw_curved_stroke, se._sample_bilinear)
        img_u8, aud = _finish_frame(canv, f24)
        color_audits[f"05-02_f{f24}"] = aud
        f_roll.append(img_u8)
        l_roll.append(desc)
    p_roll = os.path.join(out_dir, "strip_05_02_rolling_sky.png")
    _make_labeled_strip(f_roll, l_roll, p_roll, cols=2)

    # 3. Upward framing grass + curved floaters (05-05a)
    f_up = []
    l_up = []
    for f24, desc in [
        (460, "05-05a f=460 (Anchor 5: rising cobalt + tumbling petals)"),
        (510, "05-05a f=510 (late F5a rising clusters + dry-brush drag)"),
    ]:
        info = t24.get_shot_info_24(f24)
        cam = t24.get_camera_pose_24(f24)
        sky_f5 = pal.blend_skies(info["sky_a"], info["sky_b"], info["sky_blend"])
        canv = se.build_sky_background(H, W, cam["R"], cam["focal_mm"], cam["sensor_width_mm"], sky_f5)
        fls = wf.get_floaters_for_info_24(info)
        b_st = se.reciprocating_boil_state((f24 // 2) // 2)
        _draw_proof_floaters(canv, fls, cam, sky_f5, brushes, W, H, "F5", b_state=b_st)
        draw_upward_framing_grass(canv, W, H, sky_f5, brushes, info["content_f12"], "F5",
                                  sample_bilinear_fn=se._sample_bilinear)
        img_u8, aud = _finish_frame(canv, f24)
        color_audits[f"05-05a_f{f24}"] = aud
        f_up.append(img_u8)
        l_up.append(desc)
    p_up = os.path.join(out_dir, "strip_05_05a_floaters_grass.png")
    _make_labeled_strip(f_up, l_up, p_up, cols=2)

    # 4. Night Finale visual proof strip (05-06a rising cobalt ink dry-brush trails -> 05-06e frozen hold micro-boil)
    f_night = []
    l_night = []
    for f24, desc in [
        (560, "05-06a f=560 (early tilt-up cobalt dry-brush trails)"),
        (612, "05-06a f=612 (mid-sky varied-speed blots + tumbling petals)"),
        (644, "05-06a f=644 (climax rising trails into freeze)"),
        (676, "05-06e f=676 (frozen hold reciprocating micro-boil)"),
    ]:
        info = t24.get_shot_info_24(f24)
        cam = t24.get_camera_pose_24(f24)
        sky_f6 = pal.blend_skies(info["sky_a"], info["sky_b"], info["sky_blend"])
        canv = se.build_sky_background(H, W, cam["R"], cam["focal_mm"], cam["sensor_width_mm"], sky_f6)
        fls = wf.get_floaters_for_info_24(info)
        b_st = se.reciprocating_boil_state((f24 // 2) // 2)
        _draw_proof_floaters(canv, fls, cam, sky_f6, brushes, W, H, "F6", b_state=b_st)
        img_u8, aud = _finish_frame(canv, f24)
        color_audits[f"{info['shot_id']}_f{f24}"] = aud
        f_night.append(img_u8)
        l_night.append(desc)
    p_night = os.path.join(out_dir, "strip_05_06a_06e_night_finale.png")
    _make_labeled_strip(f_night, l_night, p_night, cols=2)

    # 5. Quantitative diagnostic chart PNG
    p_chart = os.path.join(out_dir, "diagnostics_wind_and_particles.png")
    _render_diagnostic_charts(wind_res, part_res, p_chart)

    all_colors_ok = all(v["ok"] for v in color_audits.values())
    return {
        "artifacts": [p_open, p_roll, p_up, p_night, p_chart],
        "color_audits": color_audits,
        "all_colors_ok": all_colors_ok,
    }


def run_all_diagnostics(out_dir: str = None, render_visuals: bool = True) -> dict:
    wind_res = audit_wind_physics()
    part_res = audit_particle_section_2a()
    time_res = audit_timing_and_boil()
    vis_res = render_visual_proofs(out_dir, wind_res, part_res) if (render_visuals and out_dir) else None

    report = {
        "wind_physics": wind_res,
        "particles_section_2a": {
            "ok": part_res["ok"],
            "shots": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("counts", "birth_pts", "exit_pts")}
                for k, v in part_res["shots"].items()
            },
        },
        "timing_and_boil": time_res,
        "visual_proofs": vis_res,
        "all_ok": bool(
            wind_res["ok"]
            and part_res["ok"]
            and time_res["ok"]
            and (vis_res["all_colors_ok"] if vis_res is not None else True)
        ),
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "motion_diagnostics_report.json"), "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description="Run automated motion-quality & visual self-review diagnostics.")
    ap.add_argument("--out", default="/tmp/motion_proof", help="Output directory for JSON report & PNG strips")
    ap.add_argument("--no-visuals", action="store_true", help="Skip PNG strip rendering (fast physics/timing check)")
    ap.add_argument("--render-clips", action="store_true", help="Also render 24fps Before-vs-After MP4 + animated GIF clips")
    ap.add_argument("--clips-out", default="/tmp/motion_clips", help="Output directory for Before-vs-After MP4/GIF clips")
    ap.add_argument("--baseline-ref", default="main", help="Git ref for BEFORE baseline when --render-clips is set")
    args = ap.parse_args()
    rep = run_all_diagnostics(out_dir=args.out, render_visuals=(not args.no_visuals))
    clips_res = None
    if args.render_clips:
        from render_motion_clips import render_before_vs_after_clips
        clips_res = render_before_vs_after_clips(out_dir=args.clips_out, baseline_ref=args.baseline_ref)
    print(json.dumps({
        "all_ok": rep["all_ok"],
        "wind_ok": rep["wind_physics"]["ok"],
        "particles_ok": rep["particles_section_2a"]["ok"],
        "timing_ok": rep["timing_and_boil"]["ok"],
        "colors_ok": rep["visual_proofs"]["all_colors_ok"] if rep["visual_proofs"] else True,
        "particles_summary": rep["particles_section_2a"]["shots"],
        "clips_summary": clips_res,
    }, indent=2))
    sys.exit(0 if rep["all_ok"] else 1)


if __name__ == "__main__":
    main()
