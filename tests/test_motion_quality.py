"""Automated motion-quality, Section 2A particle compliance, Case 25 continuity,
reciprocating micro-boil, dynamic ROOT resolution, and forbidden-color test suite.
"""
import os
import sys
import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "blender_stage"))
sys.path.insert(0, os.path.join(REPO_ROOT, "painter_stage"))

import brushes
import compositor
import motion_diagnostics as md
import palette as pal
import render_24fps
import stroke_engine as se
import terrain_math as tm
import timeline_24fps as t24
import wind_and_floaters as wf


def test_dynamic_root_resolution():
    """Touched scripts must resolve ROOT dynamically to this checkout rather than /home/antigravity."""
    for mod in (brushes, se, compositor, render_24fps, md):
        assert os.path.normpath(mod.ROOT) == os.path.normpath(REPO_ROOT), f"{mod.__name__}.ROOT mismatch: {mod.ROOT}"
        assert "/home/antigravity" not in mod.ROOT


def test_wind_gust_propagation_and_phase_lag():
    """Verify deterministic traveling gust wavefronts, depth-layered phase lag, and flower follow-through."""
    res = md.audit_wind_physics()
    assert res["deterministic"] is True
    assert res["min_bend_e_gale"] >= 0.24 - 1e-6, "Grass must never lean West in gale"
    assert res["crest_frame_fg"] <= res["crest_frame_mid"] <= res["crest_frame_bg"]
    assert res["crest_frame_flower_head"] >= res["crest_frame_mid"]
    assert res["crest_frame_x4"] >= res["crest_frame_x0"], "Gust wavefront must propagate East (+X)"
    assert res["max_flower_lag_delta"] > 0.02, "Flower heads must visibly lag stems"
    assert res["min_flower_nod_z"] < 0.0, "Flower heads should nod gently under gust compression"
    assert res["ok"] is True


def test_grass_wave_backward_compatibility():
    """Existing 4-tuple grass_wave_at API must remain backward-compatible."""
    xs = np.array([-5.0, 0.0, 5.0])
    ys = np.array([0.0, 1.0, -1.0])
    out = tm.grass_wave_at(xs, ys, 12, "gale")
    assert len(out) == 4
    be, bn, wt, up = out
    assert be.shape == xs.shape
    assert np.all(be >= 0.24)
    assert np.all((wt >= -1.0) & (wt <= 1.0))


def test_section_2a_particle_compliance():
    """Verify 0 mid-sky pop-ins, 0 mid-air pop-outs, <= 3.0x diameter displacement, and curved buoyancy."""
    res = md.audit_particle_section_2a()
    for shot_id, s in res["shots"].items():
        assert s["mid_sky_births"] == 0, f"{shot_id} has mid-sky pop-ins: {s['mid_sky_births']}"
        assert s["mid_air_deaths"] == 0, f"{shot_id} has mid-air pop-outs: {s['mid_air_deaths']}"
        assert s["downward_steps"] == 0, f"{shot_id} has downward particle steps: {s['downward_steps']}"
        assert s["max_disp_over_diam"] <= 3.0, f"{shot_id} disp/diam={s['max_disp_over_diam']} > 3.0"
        assert s["curved_tracks"] >= 10, f"{shot_id} lacks organic curved buoyancy trajectories"
    assert res["ok"] is True


def test_timing_cadence_case25_and_reciprocating_boil():
    """Verify 24fps cadence, <= 5 deg/frame moving pan velocity, Case 25 continuity, and 3-state reciprocating boil."""
    res = md.audit_timing_and_boil()
    assert res["max_beat_err_frames"] <= 1.0
    assert res["content_hold_counts"] == {2: 354}
    assert set(res["static_hold_counts"].keys()).issubset({2, 3})
    assert res["max_ones_rot_deg"] <= 5.0
    assert res["case_25"]["ok"] is True
    assert res["boil_sequence"] == [0, 1, 2, 1, 0, 1, 2, 1]
    assert res["max_still_cam_spd_w"] == 0.0
    assert res["ok"] is True


def test_world_stroke_endpoints_with_anchors():
    """Verify _compute_world_stroke_endpoints runs cleanly on real world_anchors.npz with layered wind & flower lag."""
    anc_path = os.path.join(REPO_ROOT, "blender_stage", "anchors", "world_anchors.npz")
    assert os.path.exists(anc_path)
    npz = np.load(anc_path)
    anchors = {k: npz[k] for k in npz.files}
    p_root, p_tip, bw = se._compute_world_stroke_endpoints(anchors, frame_idx=22, wind_state="gale", shot="F1")
    assert p_root.shape == anchors["pos"].shape
    assert p_tip.shape == anchors["pos"].shape
    assert np.all(np.isfinite(p_root)) and np.all(np.isfinite(p_tip))
    assert np.all((bw >= -1.01) & (bw <= 1.01))


def test_rendered_keyframes_zero_forbidden_colors(tmp_path):
    """Render lightweight keyframes across opening, rolling sky, and night upward grass and assert 0 forbidden colors."""
    rep = md.run_all_diagnostics(out_dir=str(tmp_path), render_visuals=True)
    assert rep["visual_proofs"] is not None
    assert rep["visual_proofs"]["all_colors_ok"] is True, f"Forbidden colors detected: {rep['visual_proofs']['color_audits']}"
    for art in rep["visual_proofs"]["artifacts"]:
        assert os.path.exists(art) and os.path.getsize(art) > 10_000
