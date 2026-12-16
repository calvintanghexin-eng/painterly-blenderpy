"""Automated tests for Track 3:
- Portable repository root resolution & resolution-independent compositing (720p & 1080p)
- Painterly atmospheric & medium post-compositor determinism, temporal cadence locking,
  depth-guided atmosphere, and 0 forbidden-color compliance
- Automated visual self-review scorecard & comparison sheet generation
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("painter_stage", "blender_stage"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compositor
import palette as pal
import painterly_post as ppost
import visual_self_review as vsr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_meadow(height: int, width: int) -> np.ndarray:
    """Create a clean synthetic daylight sky + meadow frame (uint8 RGB)."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    img = np.zeros((height, width, 3), dtype=np.float32)

    sky = pal.get_sky(1)
    horizon_row = int(height * 0.48)
    # Upper sky gradient
    t_sky = np.clip(y[:horizon_row] / max(horizon_row / float(height), 1e-4), 0.0, 1.0)
    img[:horizon_row] = sky["zenith"] * (1.0 - t_sky[..., None]) + sky["horizon"] * t_sky[..., None]
    # Soft cloud patch
    cloud_mask = ((x - 0.38) ** 2 / 0.04 + (y - 0.24) ** 2 / 0.008) < 1.0
    img[cloud_mask] = sky["cloud_light"]

    # Lower meadow slope with darker hollow
    img[horizon_row:] = pal.GRASS_MID * 0.65 + pal.GRASS_BRIGHT * 0.35
    hollow_mask = ((x - 0.52) ** 2 / 0.025 + (y - 0.72) ** 2 / 0.012) < 1.0
    img[hollow_mask] = pal.GRASS_DARK

    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _make_mock_brushes() -> dict:
    """Lightweight synthetic brush library for fast dissolve testing."""
    flat = np.ones((4, 32, 64), dtype=np.float32) * 0.85
    drag = np.ones((4, 32, 64), dtype=np.float32) * 0.75
    return {"flat": flat, "broad_drag": drag}


# ---------------------------------------------------------------------------
# 1. Compositor Portability & Resolution Independence (720p & 1080p)
# ---------------------------------------------------------------------------

def test_portable_repo_root_resolution(monkeypatch, tmp_path):
    assert Path(compositor.ROOT).resolve() == REPO_ROOT.resolve()
    assert "antigravity" not in compositor.ROOT

    # Explicit override wins over env and default
    override_dir = tmp_path / "custom_repo"
    override_dir.mkdir()
    assert Path(compositor.resolve_repo_root(str(override_dir))) == override_dir.resolve()

    # Env override wins over default
    env_dir = tmp_path / "env_repo"
    env_dir.mkdir()
    monkeypatch.setenv("PAINTERLY_ROOT", str(env_dir))
    assert Path(compositor.resolve_repo_root()) == env_dir.resolve()


def test_resolve_frame_resolution_720p_and_1080p(tmp_path):
    # Explicit width/height
    assert compositor.resolve_frame_resolution(width=1280, height=720) == (720, 1280)
    assert compositor.resolve_frame_resolution(width=1920, height=1080) == (1080, 1920)

    # Params width/height & resolution list
    assert compositor.resolve_frame_resolution(params={"width": 1920, "height": 1080}) == (1080, 1920)
    assert compositor.resolve_frame_resolution(params={"resolution": [1920, 1080]}) == (1080, 1920)
    assert compositor.resolve_frame_resolution(params={"resolution": [1280, 720]}) == (720, 1280)

    # Auto-detect from cached .npz depth buffer
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    np.savez(cache_dir / "frame_0000.npz", depth=np.zeros((1080, 1920), dtype=np.float32))
    assert compositor.resolve_frame_resolution(cache_dir=str(cache_dir)) == (1080, 1920)

    # Default fallback
    assert compositor.resolve_frame_resolution() == (720, 1280)


@pytest.mark.parametrize("height,width", [(720, 1280), (1080, 1920)])
def test_placeholder_and_brush_stroke_dissolve_resolution_independent(height, width):
    # Placeholder frame matches requested resolution and passes palette audit
    ph = compositor.make_placeholder_frame(height, width)
    assert ph.shape == (height, width, 3)
    assert ph.dtype == np.uint8
    audit = pal.check_forbidden_colors(ph.astype(np.float32) / 255.0)
    assert audit["ok"] is True

    # Brush stroke dissolve works cleanly at both 720p and 1080p
    brushes = _make_mock_brushes()
    img_a = np.full((height, width, 3), [100, 140, 200], dtype=np.uint8)
    img_b = np.full((height, width, 3), [180, 195, 95], dtype=np.uint8)

    mid = compositor.apply_brush_stroke_dissolve(img_a, img_b, progress=0.5, direction_x=1.0, brushes=brushes, seed=42)
    assert mid.shape == (height, width, 3)
    assert mid.dtype == np.uint8
    assert not np.array_equal(mid, img_a)
    assert not np.array_equal(mid, img_b)

    end = compositor.apply_brush_stroke_dissolve(img_a, img_b, progress=1.0, direction_x=-1.0, brushes=brushes, seed=42)
    assert np.array_equal(end, img_b)


def test_brush_stroke_dissolve_rejects_mismatched_shapes():
    brushes = _make_mock_brushes()
    img_720 = np.zeros((720, 1280, 3), dtype=np.uint8)
    img_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="matching frame shapes"):
        compositor.apply_brush_stroke_dissolve(img_720, img_1080, 0.5, 1.0, brushes)


# ---------------------------------------------------------------------------
# 2. Painterly Post-Compositor Determinism, Temporal Cadence & Palette Safety
# ---------------------------------------------------------------------------

def test_post_compositor_determinism_and_cadence_locking():
    img = _make_synthetic_meadow(360, 640)

    # On-2s cadence: frames (0, 1) match bit-for-bit; (2, 3) match; 0 != 2
    cfg_on2 = ppost.PainterlyPostParams(paper_hold_cadence=2, seed=12345)
    f0, info0 = ppost.apply_painterly_post(img, cfg_on2, frame_idx=0)
    f0_repeat, _ = ppost.apply_painterly_post(img, cfg_on2, frame_idx=0)
    f1, info1 = ppost.apply_painterly_post(img, cfg_on2, frame_idx=1)
    f2, info2 = ppost.apply_painterly_post(img, cfg_on2, frame_idx=2)
    f3, info3 = ppost.apply_painterly_post(img, cfg_on2, frame_idx=3)

    assert np.array_equal(f0, f0_repeat)
    assert np.array_equal(f0, f1)
    assert np.array_equal(f2, f3)
    assert not np.array_equal(f0, f2)
    assert info0["paper_state"] == info1["paper_state"] == 0
    assert info2["paper_state"] == info3["paper_state"] == 1

    # On-3s cadence: frames (0, 1, 2) match bit-for-bit; 3 differs
    cfg_on3 = ppost.PainterlyPostParams(paper_hold_cadence=3, seed=12345)
    g0, _ = ppost.apply_painterly_post(img, cfg_on3, frame_idx=0)
    g2, _ = ppost.apply_painterly_post(img, cfg_on3, frame_idx=2)
    g3, _ = ppost.apply_painterly_post(img, cfg_on3, frame_idx=3)
    assert np.array_equal(g0, g2)
    assert not np.array_equal(g0, g3)

    # Static lock (hold_cadence=0): identical across arbitrary frames
    cfg_static = ppost.PainterlyPostParams(paper_hold_cadence=0, seed=12345)
    s0, _ = ppost.apply_painterly_post(img, cfg_static, frame_idx=0)
    s99, _ = ppost.apply_painterly_post(img, cfg_static, frame_idx=99)
    assert np.array_equal(s0, s99)


def test_post_compositor_depth_guided_vs_fallback_and_sky_preservation():
    H, W = 360, 640
    img = _make_synthetic_meadow(H, W)
    cfg = ppost.get_preset("daylight_meadow")

    # Depth map: sky is inf, upper meadow is far (260m), lower meadow is near (12m)
    depth = np.full((H, W), np.inf, dtype=np.float32)
    horizon_row = int(H * 0.48)
    depth[horizon_row:, :] = np.linspace(260.0, 12.0, H - horizon_row, dtype=np.float32)[:, None]

    out_depth, info_depth = ppost.apply_painterly_post(img, cfg, depth=depth, frame_idx=0)
    out_fallback, info_fb = ppost.apply_painterly_post(img, cfg, depth=None, frame_idx=0)

    assert info_depth["used_depth"] is True
    assert info_fb["used_depth"] is False
    assert info_depth["palette_audit"]["ok"] is True
    assert info_fb["palette_audit"]["ok"] is True
    assert not np.array_equal(out_depth, out_fallback)


def test_post_compositor_zero_forbidden_colors_including_adversarial_inputs():
    # Adversarial frame containing pure black, pure white, bright cyan, and bright magenta
    adv = np.zeros((180, 320, 3), dtype=np.uint8)
    adv[0:45, :] = [0, 0, 0]          # pure black
    adv[45:90, :] = [255, 255, 255]   # pure white
    adv[90:135, :] = [10, 235, 225]   # forbidden cyan/teal
    adv[135:180, :] = [240, 30, 180]  # forbidden pink/magenta

    for preset_name in ppost.PRESETS:
        cfg = ppost.get_preset(preset_name)
        out, info = ppost.apply_painterly_post(adv, cfg, frame_idx=0)
        assert info["palette_audit"]["ok"] is True, f"Preset {preset_name} failed audit: {info['palette_audit']}"
        assert pal.check_forbidden_colors(out.astype(np.float32) / 255.0)["ok"] is True


def test_post_compositor_on_real_repo_anchors_and_json_params(tmp_path):
    anchor_path = REPO_ROOT / "best" / "anchors" / "anchor_1.png"
    assert anchor_path.exists()
    img = vsr.load_rgb_u8(anchor_path)

    # Test JSON parameter loading
    p_json = tmp_path / "post_override.json"
    p_json.write_text(json.dumps({"painterly_post": {"paper_tooth_strength": 0.025, "atmosphere_strength": 0.07}}))
    cfg = ppost.load_params_json(str(p_json))
    assert cfg.paper_tooth_strength == pytest.approx(0.025)
    assert cfg.atmosphere_strength == pytest.approx(0.07)

    out, info = ppost.apply_painterly_post(img, cfg, frame_idx=4)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert info["palette_audit"]["ok"] is True
    assert info["palette_audit"]["pink_magenta_pct"] == 0.0
    assert info["palette_audit"]["cyan_teal_pct"] == 0.0
    assert info["scene_lighting_mode"] == "daylight"
    assert info["horizon_detected"] is True


def test_detect_scene_lighting_and_horizon_modes():
    # 1. Synthetic daylight meadow with clear sky-to-grass horizon
    meadow = _make_synthetic_meadow(240, 426)
    res_meadow = ppost.detect_scene_lighting_and_horizon(meadow)
    assert res_meadow["scene_lighting_mode"] == "daylight"
    assert res_meadow["horizon_detected"] is True
    assert res_meadow["inferred_sky_id"] == 1

    # 2. Synthetic top-down nadir grass hollow (no sky, no horizon)
    nadir = np.zeros((240, 426, 3), dtype=np.float32)
    nadir[:] = pal.GRASS_MID * 0.7 + pal.GRASS_BRIGHT * 0.3
    nadir[60:180, 120:300] = pal.GRASS_DARK
    nadir_u8 = np.clip(np.rint(nadir * 255.0), 0, 255).astype(np.uint8)
    res_nadir = ppost.detect_scene_lighting_and_horizon(nadir_u8)
    assert res_nadir["scene_lighting_mode"] == "daylight"
    assert res_nadir["horizon_detected"] is False
    assert res_nadir["inferred_sky_id"] == 1

    # Confirm horizon veil is attenuated to 0.0 when horizon_detected=False and depth=None
    cfg = ppost.PainterlyPostParams(atmosphere_strength=0.10)
    veiled = ppost.apply_atmospheric_veil(nadir, pal.get_sky(1), cfg, depth=None, horizon_detected=False)
    assert np.array_equal(veiled, nadir)

    # 3. Synthetic white_night upward sky (low luma + cool indigo, no horizon)
    sky4 = pal.get_sky(4)
    night = np.zeros((240, 426, 3), dtype=np.float32)
    night[:] = sky4["zenith"] * 0.72 + pal.MOON_BLUE * 0.28
    night[30:70, 100:220] = sky4["cloud_light"]
    night_u8 = np.clip(np.rint(night * 255.0), 0, 255).astype(np.uint8)
    res_night = ppost.detect_scene_lighting_and_horizon(night_u8)
    assert res_night["scene_lighting_mode"] == "white_night"
    assert res_night["horizon_detected"] is False
    assert res_night["inferred_sky_id"] in (4, 5)

    # 4. Real repo anchors: daylight horizon (anchor_1), nadir hollow (anchor_4), white_night (anchor_5, anchor_6)
    expected = [
        (REPO_ROOT / "best" / "anchors" / "anchor_1.png", "daylight", True, 1),
        (REPO_ROOT / "best" / "anchors" / "anchor_4.png", "daylight", False, 1),
        (REPO_ROOT / "best" / "rev01_deliverables" / "anchors" / "anchor_5.png", "white_night", False, 4),
        (REPO_ROOT / "best" / "rev01_deliverables" / "anchors" / "anchor_6.png", "white_night", False, 5),
    ]
    for path, exp_mode, exp_hz, exp_sky in expected:
        assert path.exists(), f"Missing anchor {path}"
        det = ppost.detect_scene_lighting_and_horizon(vsr.load_rgb_u8(path))
        assert det["scene_lighting_mode"] == exp_mode, f"{path.name}: {det}"
        assert det["horizon_detected"] is exp_hz, f"{path.name}: {det}"
        assert det["inferred_sky_id"] == exp_sky, f"{path.name}: {det}"


def test_saturation_shadow_preservation_and_edge_coherence():
    cfg = ppost.PainterlyPostParams()
    anchors = [
        ("anchor_1", REPO_ROOT / "best" / "anchors" / "anchor_1.png", True),
        ("anchor_4", REPO_ROOT / "best" / "anchors" / "anchor_4.png", True),
        ("anchor_5", REPO_ROOT / "best" / "rev01_deliverables" / "anchors" / "anchor_5.png", False),
        ("anchor_6", REPO_ROOT / "best" / "rev01_deliverables" / "anchors" / "anchor_6.png", False),
    ]
    for name, path, is_daylight in anchors:
        before = vsr.load_rgb_u8(path)
        after, info = ppost.apply_painterly_post(before, cfg, frame_idx=0)
        pair = vsr.evaluate_pair(before, after, name=name)
        d = pair["delta"]

        assert info["palette_audit"]["ok"] is True
        assert d["palette_preserved_ok"] is True
        # No desaturation wash-out: sat_mean stays within -1.5% or gently enriched
        assert d["sat_mean_delta_pct"] >= -1.5, f"{name} washed out saturation: {d['sat_mean_delta_pct']}%"
        # No milky shadow lift: luma_p05 stays anchored
        assert d["luma_p05_delta"] <= 0.004, f"{name} lifted shadows: {d['luma_p05_delta']}"
        # Edge coherence preserved or improved (no blanket degradation from isotropic grain)
        assert d["edge_coherence_delta"] >= -0.002, f"{name} degraded edge coherence: {d['edge_coherence_delta']}"
        if is_daylight:
            # Daylight highlights shift warmer into sunlit cream/gold
            assert d["highlight_warmth_delta"] > 0.0, f"{name} did not warm highlights: {d['highlight_warmth_delta']}"
        else:
            assert info["scene_lighting_mode"] == "white_night"
            assert info["horizon_detected"] is False


# ---------------------------------------------------------------------------
# 3. Visual Self-Review Scorecard & Comparison Sheet Harness
# ---------------------------------------------------------------------------

def test_visual_self_review_metrics_and_sequence_temporal_stability():
    base = _make_synthetic_meadow(240, 426)
    cfg = ppost.PainterlyPostParams(paper_hold_cadence=2, seed=99)

    # Build a 6-frame sequence on-2s: (0,1), (2,3), (4,5) pairs are held
    frames = [ppost.apply_painterly_post(base, cfg, frame_idx=i)[0] for i in range(6)]
    seq_report = vsr.evaluate_sequence(frames)

    assert seq_report["summary"]["all_palette_ok"] is True
    assert seq_report["summary"]["forbidden_color_warnings"] == 0
    ts = seq_report["temporal_stability"]
    assert ts["num_frames"] == 6
    assert ts["num_transitions"] == 5
    # 3 out of 5 transitions are within held on-2s pairs (zero delta)
    assert ts["zero_delta_hold_ratio"] == pytest.approx(3.0 / 5.0)
    assert ts["mean_adj_luma_delta"] < 0.01
    assert ts["mean_adj_chroma_delta"] < 0.01


def test_visual_self_review_cli_and_artifacts(tmp_path):
    img = _make_synthetic_meadow(360, 640)
    in_png = tmp_path / "sample_anchor.png"
    Image.fromarray(img).save(in_png)

    out_dir = tmp_path / "review_out"
    rc = vsr.main([
        "--inputs", str(in_png),
        "--apply-post",
        "--preset", "daylight_meadow",
        "--panel-width", "400",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    scorecard_path = out_dir / "scorecard.json"
    comp_path = out_dir / "sample_anchor_comparison.png"
    ov_path = out_dir / "anchors_before_after_overview.png"
    assert scorecard_path.exists()
    assert comp_path.exists() and comp_path.stat().st_size > 1000
    assert ov_path.exists() and ov_path.stat().st_size > 1000

    sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
    assert sc["summary"]["all_palette_ok"] is True
    assert sc["summary"]["forbidden_color_warnings"] == 0
    assert len(sc["pairs"]) == 1
    p0 = sc["pairs"][0]
    assert "edge_coherence" in p0["after"]["texture_and_brushwork"]
    assert "dynamic_range_p95_p05" in p0["after"]["tonal_distribution"]
    assert p0["delta"]["mae_rgb"] > 0.0


def test_animated_clip_comparison_and_temporal_stability(tmp_path):
    """Verify MP4 + palettegen GIF + filmstrip generation and temporal stability audit."""
    # Build a synthetic 8-frame 24fps mini-video with realistic horizontal pan motion
    H, W = 180, 320
    base = _make_synthetic_meadow(H, W)
    # Add diagonal painterly grass/cloud strokes so horizontal pan has realistic luma & chroma motion
    yy, xx = np.mgrid[0:H, 0:W]
    stripe = (((xx + yy * 2) % 24) < 12).astype(np.int16) * 2 - 1
    chroma_stroke = np.stack([stripe * 12, stripe * 18, -stripe * 10], axis=-1)
    base = np.clip(base.astype(np.int16) + chroma_stroke, 20, 240).astype(np.uint8)
    src_frames = [np.roll(base, shift=i * 6, axis=1) for i in range(8)]
    src_mp4 = vsr.encode_mp4_h264(src_frames, tmp_path / "mini_meadow.mp4", fps=24, crf=18)
    assert src_mp4.exists() and src_mp4.stat().st_size > 500

    out_dir = tmp_path / "clip_out"
    rep = vsr.render_before_after_clip(
        video_path=src_mp4,
        start_frame=0,
        num_frames=8,
        out_dir=out_dir,
        clip_name="mini_meadow",
        cfg=ppost.PainterlyPostParams(paper_hold_cadence=2),
        clip_title="Mini Meadow Test",
        mp4_width=480,
        gif_width=360,
        gif_fps=12,
        crf=22,
    )
    assert rep["num_frames"] == 8
    ts = rep["temporal_stability"]
    assert ts["all_palette_ok"] is True
    assert ts["forbidden_color_warnings"] == 0
    assert ts["lighting_mode_flips"] == 0
    assert ts["horizon_flips"] == 0
    assert ts["lighting_modes_seen"] == ["daylight"]
    assert ts["horizon_states_seen"] == [True]
    assert ts["paper_states_count"] == 4  # 8 frames on-2s -> 4 paper states
    assert ts["temporal_flicker_free"] is True

    mp4_out = out_dir / rep["artifacts"]["mp4"]
    gif_out = out_dir / rep["artifacts"]["gif"]
    fs_out = out_dir / rep["artifacts"]["filmstrip"]
    assert mp4_out.exists() and mp4_out.stat().st_size > 1000
    assert gif_out.exists() and gif_out.stat().st_size > 1000
    assert fs_out.exists() and fs_out.stat().st_size > 1000


def test_white_night_temporal_horizon_and_tint_stability():
    """Verify upward white-night sky with dark ink-grass perimeter has 0 horizon/mode flips
    and smooth transition across mean_luma == 0.22."""
    H, W = 180, 320
    sky4 = pal.get_sky(4)
    before_frames = []
    after_frames = []
    post_infos = []
    cfg = ppost.PainterlyPostParams(paper_hold_cadence=2)

    # Ramp sky brightness smoothly across mean_luma ~ 0.25 -> 0.19 with dark ink-grass bottom
    for idx, scale in enumerate(np.linspace(1.02, 0.78, 8)):
        f = np.zeros((H, W, 3), dtype=np.float32)
        f[: int(H * 0.72)] = np.clip((sky4["zenith"] * 0.55 + pal.MOON_BLUE * 0.45) * scale, 0.0, 1.0)
        # Dark ink-grass silhouette at bottom (non-green, dark indigo)
        f[int(H * 0.72) :] = np.array([0.06, 0.09, 0.17], dtype=np.float32)
        f_u8 = np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)
        af_u8, info = ppost.apply_painterly_post(f_u8, cfg, frame_idx=idx)
        before_frames.append(f_u8)
        after_frames.append(af_u8)
        post_infos.append(info)

    ts = vsr.compute_temporal_stability(before_frames, after_frames, post_infos=post_infos)
    assert ts["all_palette_ok"] is True
    assert ts["lighting_modes_seen"] == ["white_night"]
    assert ts["lighting_mode_flips"] == 0
    assert ts["horizon_states_seen"] == [False]
    assert ts["horizon_flips"] == 0
    assert ts["after_temporal"]["max_adj_luma_delta"] < 0.03

