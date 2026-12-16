"""Automated Visual Self-Review & Render Verification Harness (Track 3).

Portable CLI & library that evaluates single frames, Before/After frame pairs,
or frame sequences and produces:
  1. Structured JSON scorecard:
     - Palette compliance / forbidden-color audit (reusing `painter_stage/palette.py`)
     - Painterly texture/brushwork richness & edge coherence metrics
     - Tonal/contrast distribution & warm-highlight / cool-shadow balance
     - Temporal stability (adjacent-frame luma/chroma delta & on-2s hold ratio)
  2. Visual comparison artifacts:
     - Side-by-side Before vs After comparison sheets
     - 200% macro detail crops (Before vs After)
     - Amplified difference heatmaps
     - Multi-anchor overview board

Pure NumPy + Pillow (zero OpenCV/SciPy dependencies).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import palette as pal
from painterly_post import (
    PRESETS as POST_PRESETS,
    PainterlyPostParams,
    apply_painterly_post,
    detect_scene_lighting_and_horizon,
    gaussian_blur_f32,
    get_preset as get_post_preset,
    load_params_json as load_post_params_json,
)


# ---------------------------------------------------------------------------
# Image & Font Utilities
# ---------------------------------------------------------------------------

def load_rgb_u8(path: str | Path) -> np.ndarray:
    """Load an image file as an RGB uint8 numpy array (H, W, 3)."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _to_f32(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Core Per-Frame Metrics
# ---------------------------------------------------------------------------

def _sobel_gradients(luma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Sobel gx, gy on a 2D float32 luminance array."""
    p = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -1.0 * p[:-2, :-2] + 1.0 * p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - 1.0 * p[2:, :-2] + 1.0 * p[2:, 2:]
    ) * 0.25
    gy = (
        -1.0 * p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - 1.0 * p[:-2, 2:]
        + 1.0 * p[2:, :-2] + 2.0 * p[2:, 1:-1] + 1.0 * p[2:, 2:]
    ) * 0.25
    return gx.astype(np.float32), gy.astype(np.float32)


def _laplacian_1px(luma: np.ndarray) -> np.ndarray:
    """Compute 4-neighbor 1-pixel Laplacian for high-frequency noise/ringing detection."""
    p = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    lap = (
        4.0 * p[1:-1, 1:-1]
        - p[:-2, 1:-1] - p[2:, 1:-1]
        - p[1:-1, :-2] - p[1:-1, 2:]
    ) * 0.25
    return lap.astype(np.float32)


def evaluate_frame(img: np.ndarray, name: str = "frame") -> Dict[str, Any]:
    """Compute structured painterly & palette quality metrics for a single RGB frame."""
    f32 = _to_f32(img)
    H, W, _ = f32.shape
    r, g, b = f32[..., 0], f32[..., 1], f32[..., 2]
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0).astype(np.float32)

    # 1. Palette compliance / forbidden-color audit
    palette_audit = pal.check_forbidden_colors(f32)

    # 2. Painterly texture, brushwork richness & edge coherence
    gx, gy = _sobel_gradients(luma)
    grad_mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    edge_energy = float(grad_mag.mean())

    # Band-pass tactile micro-texture energy (paper tooth + gouache pigment transitions)
    sigma_lo = max(0.8, 0.0014 * H)
    sigma_hi = max(2.2, 0.0045 * H)
    dog = gaussian_blur_f32(luma, sigma_lo) - gaussian_blur_f32(luma, sigma_hi)
    micro_texture_energy = float(np.sqrt(np.mean(dog * dog)))

    # High-frequency pixel noise / ringing ratio
    lap = _laplacian_1px(luma)
    hf_rms = float(np.sqrt(np.mean(lap * lap)))
    high_freq_noise_ratio = float(hf_rms / (edge_energy + 1e-6))

    # Structure tensor coherence: measures organized directional brushwork vs isotropic noise
    st_sigma = max(1.5, 0.0035 * H)
    jxx = gaussian_blur_f32(gx * gx, st_sigma)
    jyy = gaussian_blur_f32(gy * gy, st_sigma)
    jxy = gaussian_blur_f32(gx * gy, st_sigma)
    trace = jxx + jyy
    diff_sq = (jxx - jyy) ** 2 + 4.0 * (jxy ** 2)
    coherence_map = diff_sq / (trace * trace + 1e-8)
    # Weight coherence by local edge presence so flat sky doesn't dilute brushwork score
    edge_w = np.clip(grad_mag / (float(np.percentile(grad_mag, 85)) + 1e-6), 0.0, 1.0)
    w_sum = float(edge_w.sum())
    edge_coherence = float((coherence_map * edge_w).sum() / w_sum) if w_sum > 1e-5 else 0.0

    # 3. Tonal & color distribution
    p05, p50, p95 = [float(x) for x in np.percentile(luma, [5, 50, 95])]
    hi_thresh = float(np.percentile(luma, 85))
    lo_thresh = float(np.percentile(luma, 15))
    hi_mask = luma >= hi_thresh
    lo_mask = luma <= lo_thresh
    highlight_warmth = float((r[hi_mask] - b[hi_mask]).mean()) if np.any(hi_mask) else 0.0
    shadow_coolness = float((b[lo_mask] - r[lo_mask]).mean()) if np.any(lo_mask) else 0.0

    return {
        "name": name,
        "resolution": {"width": int(W), "height": int(H)},
        "palette_audit": palette_audit,
        "texture_and_brushwork": {
            "edge_energy": round(edge_energy, 6),
            "micro_texture_energy": round(micro_texture_energy, 6),
            "high_freq_noise_ratio": round(high_freq_noise_ratio, 5),
            "edge_coherence": round(edge_coherence, 5),
        },
        "tonal_distribution": {
            "luma_mean": round(float(luma.mean()), 5),
            "luma_std": round(float(luma.std()), 5),
            "luma_p05": round(p05, 5),
            "luma_p50": round(p50, 5),
            "luma_p95": round(p95, 5),
            "dynamic_range_p95_p05": round(p95 - p05, 5),
            "sat_mean": round(float(sat.mean()), 5),
            "sat_p95": round(float(np.percentile(sat, 95)), 5),
            "highlight_warmth": round(highlight_warmth, 5),
            "shadow_coolness": round(shadow_coolness, 5),
        },
    }


def evaluate_pair(
    before_img: np.ndarray,
    after_img: np.ndarray,
    name: str = "pair",
) -> Dict[str, Any]:
    """Evaluate a Before/After frame pair and return structured metrics + deltas."""
    if before_img.shape != after_img.shape:
        raise ValueError(f"Before/After shape mismatch: {before_img.shape} vs {after_img.shape}")

    m_before = evaluate_frame(before_img, name=f"{name}_before")
    m_after = evaluate_frame(after_img, name=f"{name}_after")

    bf = _to_f32(before_img)
    af = _to_f32(after_img)
    diff = np.abs(af - bf)

    def _pct_delta(new_val: float, old_val: float) -> float:
        return round(((new_val - old_val) / (abs(old_val) + 1e-8)) * 100.0, 3)

    tb_b = m_before["texture_and_brushwork"]
    tb_a = m_after["texture_and_brushwork"]
    td_b = m_before["tonal_distribution"]
    td_a = m_after["tonal_distribution"]

    return {
        "name": name,
        "before": m_before,
        "after": m_after,
        "delta": {
            "mae_rgb": round(float(diff.mean()), 6),
            "rmse_rgb": round(float(np.sqrt(np.mean(diff * diff))), 6),
            "max_abs_diff": round(float(diff.max()), 5),
            "luma_shift": round(td_a["luma_mean"] - td_b["luma_mean"], 5),
            "luma_p05_delta": round(td_a["luma_p05"] - td_b["luma_p05"], 5),
            "sat_mean_delta_pct": _pct_delta(td_a["sat_mean"], td_b["sat_mean"]),
            "highlight_warmth_delta": round(td_a["highlight_warmth"] - td_b["highlight_warmth"], 5),
            "edge_energy_delta_pct": _pct_delta(tb_a["edge_energy"], tb_b["edge_energy"]),
            "micro_texture_delta_pct": _pct_delta(tb_a["micro_texture_energy"], tb_b["micro_texture_energy"]),
            "edge_coherence_delta": round(tb_a["edge_coherence"] - tb_b["edge_coherence"], 5),
            "high_freq_noise_ratio_delta": round(
                tb_a["high_freq_noise_ratio"] - tb_b["high_freq_noise_ratio"], 5
            ),
            "palette_preserved_ok": bool(m_after["palette_audit"]["ok"]),
        },
    }


def evaluate_sequence(
    frames: Sequence[np.ndarray],
    names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a sequence of RGB frames for per-frame quality and temporal stability."""
    n = len(frames)
    if n == 0:
        raise ValueError("evaluate_sequence requires at least one frame.")

    frame_reports: List[Dict[str, Any]] = []
    adj_luma_deltas: List[float] = []
    adj_chroma_deltas: List[float] = []
    adj_rgb_maes: List[float] = []

    prev_f32: Optional[np.ndarray] = None
    prev_luma: Optional[np.ndarray] = None
    prev_chroma: Optional[np.ndarray] = None

    for idx, img in enumerate(frames):
        lbl = names[idx] if (names and idx < len(names)) else f"frame_{idx:04d}"
        frame_reports.append(evaluate_frame(img, name=lbl))

        cur_f32 = _to_f32(img)
        cur_luma = 0.2126 * cur_f32[..., 0] + 0.7152 * cur_f32[..., 1] + 0.0722 * cur_f32[..., 2]
        # Simple perceptual chroma channels (R - Y, B - Y)
        cur_chroma = np.stack([cur_f32[..., 0] - cur_luma, cur_f32[..., 2] - cur_luma], axis=-1)

        if prev_f32 is not None and prev_f32.shape == cur_f32.shape:
            adj_luma_deltas.append(float(np.abs(cur_luma - prev_luma).mean()))
            adj_chroma_deltas.append(float(np.abs(cur_chroma - prev_chroma).mean()))
            adj_rgb_maes.append(float(np.abs(cur_f32 - prev_f32).mean()))

        prev_f32 = cur_f32
        prev_luma = cur_luma
        prev_chroma = cur_chroma

    if adj_luma_deltas:
        hold_pairs = sum(1 for d in adj_rgb_maes if d < 1e-4)
        temporal = {
            "num_frames": n,
            "num_transitions": len(adj_luma_deltas),
            "mean_adj_luma_delta": round(float(np.mean(adj_luma_deltas)), 6),
            "max_adj_luma_delta": round(float(np.max(adj_luma_deltas)), 6),
            "mean_adj_chroma_delta": round(float(np.mean(adj_chroma_deltas)), 6),
            "max_adj_chroma_delta": round(float(np.max(adj_chroma_deltas)), 6),
            "mean_adj_rgb_mae": round(float(np.mean(adj_rgb_maes)), 6),
            "zero_delta_hold_ratio": round(hold_pairs / len(adj_rgb_maes), 4),
            "per_step_luma_delta": [round(x, 6) for x in adj_luma_deltas],
            "per_step_chroma_delta": [round(x, 6) for x in adj_chroma_deltas],
        }
    else:
        temporal = {
            "num_frames": n,
            "num_transitions": 0,
            "mean_adj_luma_delta": 0.0,
            "max_adj_luma_delta": 0.0,
            "mean_adj_chroma_delta": 0.0,
            "max_adj_chroma_delta": 0.0,
            "mean_adj_rgb_mae": 0.0,
            "zero_delta_hold_ratio": 0.0,
            "per_step_luma_delta": [],
            "per_step_chroma_delta": [],
        }

    warnings = sum(1 for r in frame_reports if not r["palette_audit"]["ok"])
    return {
        "summary": {
            "num_frames": n,
            "forbidden_color_warnings": warnings,
            "all_palette_ok": warnings == 0,
        },
        "temporal_stability": temporal,
        "frames": frame_reports,
    }


# ---------------------------------------------------------------------------
# Visual Comparison Artifacts (Side-by-Side, 200% Macro Crops, Diff Heatmap)
# ---------------------------------------------------------------------------

def render_diff_heatmap(
    before_img: np.ndarray,
    after_img: np.ndarray,
    gain: float = 8.0,
) -> np.ndarray:
    """Render an amplified perceptual difference heatmap (uint8 RGB) between two frames.

    Maps amplified RGB difference magnitude `|After - Before| * gain` onto a
    painterly dark-indigo -> warm-ochre -> cream-gold ramp for instant legibility.
    """
    bf = _to_f32(before_img)
    af = _to_f32(after_img)
    mag = np.sqrt(np.mean((af - bf) ** 2, axis=2))
    t = np.clip(mag * float(gain), 0.0, 1.0)

    # 4-stop ramp: deep slate (#161C2E) -> muted cobalt (#2C5898) -> warm ochre (#E09B46) -> cream (#F8F2D8)
    stops_x = np.array([0.0, 0.30, 0.68, 1.0], dtype=np.float32)
    stops_rgb = np.array([
        [22, 28, 46],
        [44, 88, 152],
        [224, 155, 70],
        [248, 242, 216],
    ], dtype=np.float32)

    out = np.zeros((*t.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops_x, stops_rgb[:, c])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def select_macro_crop_box(
    img: np.ndarray,
    crop_w: int = 210,
    crop_h: int = 120,
) -> Tuple[int, int, int, int]:
    """Select an informative focal crop box (x0, y0, x1, y1) with strong brushwork detail."""
    H, W, _ = img.shape
    cw = min(int(crop_w), W)
    ch = min(int(crop_h), H)
    f32 = _to_f32(img)
    luma = 0.2126 * f32[..., 0] + 0.7152 * f32[..., 1] + 0.0722 * f32[..., 2]
    gx, gy = _sobel_gradients(luma)
    energy = np.sqrt(gx * gx + gy * gy)

    # Downsample energy grid for fast sliding-window focal search
    step = max(8, min(cw, ch) // 6)
    margin_x = max(0, int(W * 0.06))
    margin_y = max(0, int(H * 0.06))
    best_score = -1.0
    best_box = ((W - cw) // 2, (H - ch) // 2, (W + cw) // 2, (H + ch) // 2)

    max_x = max(margin_x, W - cw - margin_x)
    max_y = max(margin_y, H - ch - margin_y)
    for y0 in range(margin_y, max_y + 1, step):
        for x0 in range(margin_x, max_x + 1, step):
            patch_e = float(energy[y0 : y0 + ch, x0 : x0 + cw].mean())
            if patch_e > best_score:
                best_score = patch_e
                best_box = (x0, y0, x0 + cw, y0 + ch)
    return best_box


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: ImageFont.ImageFont, accent=(241, 238, 228)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    draw.rectangle([x, y, x + tw + pad_x * 2, y + th + pad_y * 2], fill=(20, 25, 36))
    draw.text((x + pad_x, y + pad_y), text, fill=accent, font=font)


def build_pair_comparison_sheet(
    before_img: np.ndarray,
    after_img: np.ndarray,
    out_png: str | Path,
    label: str = "Anchor",
    pair_metrics: Optional[Dict[str, Any]] = None,
    gain: float = 8.0,
    panel_w: int = 620,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Path:
    """Build a crisp 2-row visual review sheet:
      Row 1: Before (full frame) | After (full frame) with crop box outline
      Row 2: 200% Macro Crop Before | 200% Macro Crop After | Amplified Diff Heatmap
    """
    H, W, _ = before_img.shape
    panel_h = int(round(panel_w * (H / float(W))))
    pad = 12
    header_h = 44

    # 3 equal panels on bottom row matching total width of 2 top panels
    total_w = panel_w * 2 + pad * 3
    bot_w = (total_w - pad * 4) // 3
    bot_h = int(round(bot_w * 0.62))
    total_h = header_h + panel_h + pad + bot_h + pad * 2

    sheet = Image.new("RGB", (total_w, total_h), (26, 31, 42))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_font(14)
    font_lbl = _load_font(13)

    # Header summary line (concise so it never clips at panel_w=620)
    hdr_text = f"{label} ({W}x{H})"
    if pair_metrics:
        d = pair_metrics["delta"]
        a_ok = "PASS (0)" if pair_metrics["after"]["palette_audit"]["ok"] else "WARN"
        pi = pair_metrics.get("post_info", {})
        mode_tag = ""
        if pi.get("scene_lighting_mode"):
            hz = "H" if pi.get("horizon_detected") else "no-H"
            mode_tag = f" [{pi['scene_lighting_mode']}/{hz}]"
        hdr_text += (
            f"{mode_tag}"
            f"  |  Palette: {a_ok}"
            f"  |  Sat: {d['sat_mean_delta_pct']:+.1f}%"
            f"  |  Coh: {pair_metrics['after']['texture_and_brushwork']['edge_coherence']:.3f}"
            f" ({d['edge_coherence_delta']:+.3f})"
            f"  |  MAE: {d['mae_rgb']:.4f}"
        )
    draw.text((pad, 13), hdr_text, fill=(239, 235, 225), font=font_hdr)

    # Choose 200% macro crop box (exact half of bottom panel dimensions in source pixels)
    src_cw = max(32, min(W, bot_w // 2))
    src_ch = max(32, min(H, bot_h // 2))
    x0, y0, x1, y1 = crop_box if crop_box is not None else select_macro_crop_box(before_img, src_cw, src_ch)

    # Top row: Before | After
    pil_before = Image.fromarray(before_img).resize((panel_w, panel_h), Image.LANCZOS)
    pil_after = Image.fromarray(after_img).resize((panel_w, panel_h), Image.LANCZOS)

    top_y = header_h
    bx, ax = pad, pad * 2 + panel_w
    sheet.paste(pil_before, (bx, top_y))
    sheet.paste(pil_after, (ax, top_y))

    # Subtle crop indicator rectangle on both top panels
    sx = panel_w / float(W)
    sy = panel_h / float(H)
    for ox in (bx, ax):
        draw.rectangle(
            [ox + x0 * sx, top_y + y0 * sy, ox + x1 * sx, top_y + y1 * sy],
            outline=(248, 224, 130),
            width=2,
        )

    _draw_badge(draw, bx + 8, top_y + 8, "BEFORE (Baseline)", font_lbl, accent=(235, 232, 224))
    _draw_badge(draw, ax + 8, top_y + 8, "AFTER (Track 3 Post)", font_lbl, accent=(201, 212, 106))

    # Bottom row: 200% Macro Before | 200% Macro After | Amplified Diff Heatmap
    crop_b = Image.fromarray(before_img[y0:y1, x0:x1]).resize((bot_w, bot_h), Image.NEAREST)
    crop_a = Image.fromarray(after_img[y0:y1, x0:x1]).resize((bot_w, bot_h), Image.NEAREST)
    heatmap = render_diff_heatmap(before_img, after_img, gain=gain)
    pil_heat = Image.fromarray(heatmap).resize((bot_w, bot_h), Image.LANCZOS)

    bot_y = top_y + panel_h + pad
    cx0 = pad
    cx1 = pad * 2 + bot_w
    cx2 = pad * 3 + bot_w * 2
    sheet.paste(crop_b, (cx0, bot_y))
    sheet.paste(crop_a, (cx1, bot_y))
    sheet.paste(pil_heat, (cx2, bot_y))

    _draw_badge(draw, cx0 + 8, bot_y + 8, "200% Macro Crop — BEFORE", font_lbl, accent=(235, 232, 224))
    _draw_badge(draw, cx1 + 8, bot_y + 8, "200% Macro Crop — AFTER", font_lbl, accent=(201, 212, 106))
    _draw_badge(draw, cx2 + 8, bot_y + 8, f"Diff Heatmap ({gain:g}x Amplified)", font_lbl, accent=(248, 224, 130))

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def build_overview_sheet(
    pairs: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    out_png: str | Path,
    panel_w: int = 560,
) -> Path:
    """Build a multi-row Before | After overview comparison board across multiple anchors."""
    if not pairs:
        raise ValueError("build_overview_sheet requires at least one pair.")
    H0, W0, _ = pairs[0][1].shape
    panel_h = int(round(panel_w * (H0 / float(W0))))
    pad = 10
    header_h = 38
    total_w = panel_w * 2 + pad * 3
    total_h = header_h + len(pairs) * (panel_h + pad) + pad

    sheet = Image.new("RGB", (total_w, total_h), (26, 31, 42))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_font(18)
    font_lbl = _load_font(14)

    draw.text((pad + 6, 8), "BEFORE (Baseline Anchors)", fill=(239, 235, 225), font=font_hdr)
    draw.text((pad * 2 + panel_w + 6, 8), "AFTER (Track 3 Painterly Post-Compositor)", fill=(201, 212, 106), font=font_hdr)

    for idx, (lbl, before_img, after_img) in enumerate(pairs):
        y = header_h + idx * (panel_h + pad)
        pb = Image.fromarray(before_img).resize((panel_w, panel_h), Image.LANCZOS)
        pa = Image.fromarray(after_img).resize((panel_w, panel_h), Image.LANCZOS)
        sheet.paste(pb, (pad, y))
        sheet.paste(pa, (pad * 2 + panel_w, y))
        _draw_badge(draw, pad + 8, y + 8, f"{lbl} — Before", font_lbl)
        _draw_badge(draw, pad * 2 + panel_w + 8, y + 8, f"{lbl} — After", font_lbl, accent=(201, 212, 106))

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# Animated Before-vs-After Clip Comparison & Temporal Stability Audit
# ---------------------------------------------------------------------------

def _adjacent_frame_deltas(frames: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Compute adjacent-frame luma, chroma, and RGB deltas for a frame sequence."""
    adj_luma: List[float] = []
    adj_chroma: List[float] = []
    adj_rgb: List[float] = []
    prev_f32: Optional[np.ndarray] = None
    prev_luma: Optional[np.ndarray] = None
    prev_chroma: Optional[np.ndarray] = None

    for img in frames:
        cur_f32 = _to_f32(img)
        cur_luma = 0.2126 * cur_f32[..., 0] + 0.7152 * cur_f32[..., 1] + 0.0722 * cur_f32[..., 2]
        cur_chroma = np.stack([cur_f32[..., 0] - cur_luma, cur_f32[..., 2] - cur_luma], axis=-1)
        if prev_f32 is not None and prev_f32.shape == cur_f32.shape:
            adj_luma.append(float(np.abs(cur_luma - prev_luma).mean()))
            adj_chroma.append(float(np.abs(cur_chroma - prev_chroma).mean()))
            adj_rgb.append(float(np.abs(cur_f32 - prev_f32).mean()))
        prev_f32 = cur_f32
        prev_luma = cur_luma
        prev_chroma = cur_chroma

    if not adj_luma:
        return {
            "mean_adj_luma_delta": 0.0,
            "max_adj_luma_delta": 0.0,
            "mean_adj_chroma_delta": 0.0,
            "max_adj_chroma_delta": 0.0,
            "mean_adj_rgb_mae": 0.0,
            "zero_delta_hold_ratio": 0.0,
        }

    hold_pairs = sum(1 for d in adj_rgb if d < 1e-4)
    return {
        "mean_adj_luma_delta": round(float(np.mean(adj_luma)), 6),
        "max_adj_luma_delta": round(float(np.max(adj_luma)), 6),
        "mean_adj_chroma_delta": round(float(np.mean(adj_chroma)), 6),
        "max_adj_chroma_delta": round(float(np.max(adj_chroma)), 6),
        "mean_adj_rgb_mae": round(float(np.mean(adj_rgb)), 6),
        "zero_delta_hold_ratio": round(hold_pairs / len(adj_rgb), 4),
    }


def compute_temporal_stability(
    before_frames: Sequence[np.ndarray],
    after_frames: Sequence[np.ndarray],
    post_infos: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Audit temporal stability, palette compliance, and lighting/horizon lock across a clip."""
    if len(before_frames) != len(after_frames) or not before_frames:
        raise ValueError("before_frames and after_frames must be non-empty and have equal length.")

    before_ts = _adjacent_frame_deltas(before_frames)
    after_ts = _adjacent_frame_deltas(after_frames)

    luma_ratio = (
        round(after_ts["mean_adj_luma_delta"] / before_ts["mean_adj_luma_delta"], 4)
        if before_ts["mean_adj_luma_delta"] > 1e-8
        else 1.0
    )
    chroma_ratio = (
        round(after_ts["mean_adj_chroma_delta"] / before_ts["mean_adj_chroma_delta"], 4)
        if before_ts["mean_adj_chroma_delta"] > 1e-8
        else 1.0
    )

    forbidden_warnings = 0
    lighting_modes: List[str] = []
    horizon_states: List[bool] = []
    sky_ids: List[int] = []
    paper_states: List[int] = []
    pair_maes: List[float] = []

    for idx, (bf_u8, af_u8) in enumerate(zip(before_frames, after_frames)):
        bf = _to_f32(bf_u8)
        af = _to_f32(af_u8)
        pair_maes.append(float(np.abs(af - bf).mean()))

        audit = pal.check_forbidden_colors(af)
        if not audit["ok"]:
            forbidden_warnings += 1

        if post_infos is not None and idx < len(post_infos):
            info = post_infos[idx]
            lighting_modes.append(str(info.get("scene_lighting_mode", "unknown")))
            horizon_states.append(bool(info.get("horizon_detected", False)))
            sky_ids.append(int(info.get("resolved_sky_id", 0)))
            if "paper_state" in info:
                paper_states.append(int(info["paper_state"]))
        else:
            det = detect_scene_lighting_and_horizon(bf_u8)
            lighting_modes.append(str(det["scene_lighting_mode"]))
            horizon_states.append(bool(det["horizon_detected"]))
            sky_ids.append(int(det["inferred_sky_id"]))

    lighting_mode_flips = sum(1 for a, b in zip(lighting_modes, lighting_modes[1:]) if a != b)
    horizon_flips = sum(1 for a, b in zip(horizon_states, horizon_states[1:]) if a != b)

    chroma_abs_diff = abs(after_ts["mean_adj_chroma_delta"] - before_ts["mean_adj_chroma_delta"])
    luma_abs_diff = abs(after_ts["mean_adj_luma_delta"] - before_ts["mean_adj_luma_delta"])
    return {
        "num_frames": len(before_frames),
        "forbidden_color_warnings": forbidden_warnings,
        "all_palette_ok": forbidden_warnings == 0,
        "mean_before_after_mae_rgb": round(float(np.mean(pair_maes)), 6),
        "lighting_modes_seen": sorted(set(lighting_modes)),
        "lighting_mode_flips": lighting_mode_flips,
        "horizon_states_seen": sorted(set(horizon_states)),
        "horizon_flips": horizon_flips,
        "sky_ids_seen": sorted(set(sky_ids)),
        "paper_states_count": len(set(paper_states)),
        "before_temporal": before_ts,
        "after_temporal": after_ts,
        "temporal_delta_ratio_luma": luma_ratio,
        "temporal_delta_ratio_chroma": chroma_ratio,
        "temporal_flicker_free": (
            forbidden_warnings == 0
            and lighting_mode_flips == 0
            and horizon_flips == 0
            and (0.80 <= luma_ratio <= 1.25 or luma_abs_diff < 0.0015)
            and (0.80 <= chroma_ratio <= 1.25 or chroma_abs_diff < 0.0015)
        ),
    }


def extract_video_clip_frames(
    video_path: str | Path,
    start_frame: int = 0,
    num_frames: int = 72,
) -> Tuple[List[np.ndarray], float]:
    """Decode [start_frame, start_frame + num_frames) RGB uint8 frames from a video file."""
    import av

    frames: List[np.ndarray] = []
    end_frame = int(start_frame) + int(num_frames)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 24.0
        for idx, frame in enumerate(container.decode(video=0)):
            if idx < start_frame:
                continue
            if idx >= end_frame:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise ValueError(f"No frames extracted from {video_path} at [{start_frame}:{end_frame}].")
    return frames, fps


def compose_side_by_side_hud_frame(
    before_img: np.ndarray,
    after_img: np.ndarray,
    frame_idx: int,
    total_frames: int,
    post_info: Dict[str, Any],
    clip_title: str = "Track 3 Clip",
    out_width: int = 1280,
    fps: float = 24.0,
) -> np.ndarray:
    """Compose a crisp side-by-side BEFORE | AFTER frame with HUD metadata."""
    H, W, _ = before_img.shape
    divider = 4
    panel_w = max(160, ((int(out_width) - divider) // 2) & ~1)
    panel_h = max(90, int(round(panel_w * (H / float(W)))) & ~1)
    hud_h = 34
    total_w = (panel_w * 2 + divider) & ~1
    total_h = (hud_h + panel_h) & ~1

    canvas = Image.new("RGB", (total_w, total_h), (22, 27, 38))
    draw = ImageDraw.Draw(canvas)
    font_hud = _load_font(13 if total_w >= 900 else 11)
    font_badge = _load_font(13 if total_w >= 900 else 11)

    mode = post_info.get("scene_lighting_mode", "daylight")
    hz = "Horizon:ON" if post_info.get("horizon_detected") else "Horizon:OFF"
    pstate = post_info.get("paper_state", 0)
    sec = frame_idx / max(fps, 1.0)
    hud_text = (
        f"{clip_title}  |  Frame {frame_idx + 1:03d}/{total_frames:03d} ({sec:4.2f}s @ {fps:g}fps)"
        f"  |  Mode: {mode}  |  {hz}  |  Paper(on-2s): #{pstate}"
    )
    draw.text((10, 9), hud_text, fill=(239, 235, 225), font=font_hud)

    pb = Image.fromarray(before_img).resize((panel_w, panel_h), Image.LANCZOS)
    pa = Image.fromarray(after_img).resize((panel_w, panel_h), Image.LANCZOS)
    canvas.paste(pb, (0, hud_h))
    canvas.paste(pa, (panel_w + divider, hud_h))

    # Subtle vertical divider
    draw.rectangle([panel_w, hud_h, panel_w + divider - 1, total_h - 1], fill=(241, 238, 228))

    _draw_badge(draw, 10, hud_h + 10, "BEFORE (Baseline)", font_badge, accent=(235, 232, 224))
    _draw_badge(draw, panel_w + divider + 10, hud_h + 10, "AFTER (Track 3 Post)", font_badge, accent=(201, 212, 106))
    return np.asarray(canvas, dtype=np.uint8)


def encode_mp4_h264(
    frames: Sequence[np.ndarray],
    out_mp4: str | Path,
    fps: int = 24,
    crf: int = 22,
) -> Path:
    """Encode RGB uint8 frames to H.264 yuv420p MP4 (uses ffmpeg CLI if available, else PyAV)."""
    if not frames:
        raise ValueError("encode_mp4_h264 requires at least one frame.")
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W, _ = frames[0].shape
    W_even = W & ~1
    H_even = H & ~1

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W_even}x{H_even}", "-r", str(int(fps)),
            "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", str(int(crf)), "-preset", "medium",
            "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f[:H_even, :W_even, :]).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg MP4 encode failed: {stderr}")
        return out_path

    import av

    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width = W_even
        stream.height = H_even
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf)), "preset": "medium"}
        for f in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:H_even, :W_even, :]), format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return out_path


def encode_gif_palette(
    frames: Sequence[np.ndarray],
    out_gif: str | Path,
    src_fps: int = 24,
    gif_fps: int = 12,
    width: int = 960,
) -> Path:
    """Encode crisp animated GIF using FFmpeg palettegen/paletteuse (CLI or embedded PyAV)."""
    if not frames:
        raise ValueError("encode_gif_palette requires at least one frame.")
    out_path = Path(out_gif)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    step = max(1, int(round(float(src_fps) / max(float(gif_fps), 1.0))))
    sub_frames = list(frames[::step])
    H, W, _ = sub_frames[0].shape
    target_w = min(int(width), W) & ~1
    target_h = max(2, int(round(target_w * (H / float(W))))) & ~1

    resized = [
        np.asarray(Image.fromarray(f).resize((target_w, target_h), Image.LANCZOS), dtype=np.uint8)
        if (f.shape[1] != target_w or f.shape[0] != target_h)
        else f
        for f in sub_frames
    ]

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        vf = (
            f"fps={int(gif_fps)},split[s0][s1];"
            f"[s0]palettegen=max_colors=256:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
        )
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{target_w}x{target_h}", "-r", str(int(gif_fps)),
            "-i", "pipe:0",
            "-vf", vf, "-loop", "0",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f in resized:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg GIF encode failed: {stderr}")
        return out_path

    # Embedded FFmpeg palettegen/paletteuse via PyAV libavfilter
    import av
    from fractions import Fraction

    tb = Fraction(1, int(gif_fps))
    graph = av.filter.Graph()
    src = graph.add_buffer(width=target_w, height=target_h, format="rgb24", time_base=tb)
    split = graph.add("split")
    pgen = graph.add("palettegen", "max_colors=256:stats_mode=diff")
    puse = graph.add("paletteuse", "dither=bayer:bayer_scale=3:diff_mode=rectangle")
    sink = graph.add("buffersink")

    src.link_to(split)
    split.link_to(pgen, 0, 0)
    split.link_to(puse, 1, 0)
    pgen.link_to(puse, 0, 1)
    puse.link_to(sink)
    graph.configure()

    for idx, f in enumerate(resized):
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
        vf.pts = idx
        vf.time_base = tb
        src.push(vf)
    src.push(None)

    pal_frames = []
    while True:
        try:
            pal_frames.append(sink.pull())
        except (av.EOFError, av.BlockingIOError):
            break

    with av.open(str(out_path), mode="w", format="gif") as container:
        stream = container.add_stream("gif", rate=int(gif_fps))
        stream.width = target_w
        stream.height = target_h
        stream.pix_fmt = "pal8"
        for pf in pal_frames:
            for pkt in stream.encode(pf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return out_path


def build_clip_filmstrip(
    before_frames: Sequence[np.ndarray],
    after_frames: Sequence[np.ndarray],
    out_png: str | Path,
    label: str = "Clip",
    num_samples: int = 6,
    panel_w: int = 230,
) -> Path:
    """Build a 2-row x N-column Before vs After filmstrip for visual temporal inspection."""
    n = min(len(before_frames), len(after_frames))
    if n == 0:
        raise ValueError("build_clip_filmstrip requires at least one frame.")
    k = min(int(num_samples), n)
    indices = [int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)] if k > 1 else [0]

    H, W, _ = before_frames[0].shape
    panel_h = int(round(panel_w * (H / float(W))))
    pad = 8
    header_h = 34
    total_w = k * panel_w + (k + 1) * pad
    total_h = header_h + 2 * panel_h + 3 * pad

    sheet = Image.new("RGB", (total_w, total_h), (26, 31, 42))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_font(14)
    font_lbl = _load_font(11)
    draw.text((pad, 9), f"{label} — {k}-Frame Temporal Filmstrip (Row 1: BEFORE  |  Row 2: AFTER)", fill=(239, 235, 225), font=font_hdr)

    for col, fidx in enumerate(indices):
        x = pad + col * (panel_w + pad)
        y_b = header_h
        y_a = header_h + panel_h + pad
        pb = Image.fromarray(before_frames[fidx]).resize((panel_w, panel_h), Image.LANCZOS)
        pa = Image.fromarray(after_frames[fidx]).resize((panel_w, panel_h), Image.LANCZOS)
        sheet.paste(pb, (x, y_b))
        sheet.paste(pa, (x, y_a))
        _draw_badge(draw, x + 5, y_b + 5, f"BEFORE F{fidx:02d}", font_lbl, accent=(235, 232, 224))
        _draw_badge(draw, x + 5, y_a + 5, f"AFTER F{fidx:02d}", font_lbl, accent=(201, 212, 106))

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def render_before_after_clip(
    video_path: str | Path,
    start_frame: int,
    num_frames: int,
    out_dir: str | Path,
    clip_name: str,
    cfg: Optional[PainterlyPostParams] = None,
    clip_title: Optional[str] = None,
    mp4_width: int = 1280,
    gif_width: int = 960,
    gif_fps: int = 12,
    crf: int = 22,
    render_gif: bool = True,
    render_filmstrip: bool = True,
) -> Dict[str, Any]:
    """Extract a 24fps clip, apply painterly_post frame-by-frame, audit temporal stability,
    and render side-by-side H.264 MP4 + animated palettegen/paletteuse GIF + filmstrip PNG.
    """
    params = cfg if cfg is not None else PainterlyPostParams()
    before_frames, src_fps = extract_video_clip_frames(video_path, start_frame=start_frame, num_frames=num_frames)

    after_frames: List[np.ndarray] = []
    post_infos: List[Dict[str, Any]] = []
    sbs_frames: List[np.ndarray] = []
    title = clip_title or clip_name

    for idx, bf in enumerate(before_frames):
        af, info = apply_painterly_post(bf, params, frame_idx=idx)
        after_frames.append(af)
        post_infos.append(info)
        sbs_frames.append(
            compose_side_by_side_hud_frame(
                bf, af,
                frame_idx=idx,
                total_frames=len(before_frames),
                post_info=info,
                clip_title=title,
                out_width=mp4_width,
                fps=src_fps,
            )
        )

    temporal = compute_temporal_stability(before_frames, after_frames, post_infos=post_infos)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    mp4_path = encode_mp4_h264(sbs_frames, out_root / f"{clip_name}_before_after_24fps.mp4", fps=int(round(src_fps)), crf=crf)

    artifacts: Dict[str, Any] = {
        "mp4": str(mp4_path.name),
        "mp4_bytes": int(mp4_path.stat().st_size),
    }

    if render_gif:
        gif_path = encode_gif_palette(
            sbs_frames,
            out_root / f"{clip_name}_before_after.gif",
            src_fps=int(round(src_fps)),
            gif_fps=int(gif_fps),
            width=int(gif_width),
        )
        artifacts["gif"] = str(gif_path.name)
        artifacts["gif_bytes"] = int(gif_path.stat().st_size)

    if render_filmstrip:
        fs_path = build_clip_filmstrip(
            before_frames, after_frames,
            out_root / f"{clip_name}_filmstrip.png",
            label=title,
        )
        artifacts["filmstrip"] = str(fs_path.name)

    return {
        "clip_name": clip_name,
        "clip_title": title,
        "source_video": str(video_path),
        "start_frame": int(start_frame),
        "num_frames": len(before_frames),
        "fps": round(src_fps, 3),
        "duration_sec": round(len(before_frames) / max(src_fps, 1.0), 3),
        "temporal_stability": temporal,
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Automated Visual Self-Review & Render Verification Harness."
    )
    ap.add_argument("--input", default=None, help="Evaluate a single frame image.")
    ap.add_argument("--before", default=None, help="Baseline image for Before/After comparison.")
    ap.add_argument("--after", default=None, help="Processed image for Before/After comparison.")
    ap.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="List of anchor/frame images to evaluate (use with --apply-post for automated Before/After review).",
    )
    ap.add_argument("--sequence-dir", default=None, help="Directory of ordered frames to audit for temporal stability.")
    ap.add_argument("--video", default=None, help="Source MP4 video for animated Before-vs-After clip comparison.")
    ap.add_argument(
        "--clip",
        action="append",
        default=None,
        help="Clip spec 'name:start_frame:num_frames' (repeatable; used with --video).",
    )
    ap.add_argument("--mp4-width", type=int, default=1280, help="Output width for side-by-side 24fps H.264 MP4s.")
    ap.add_argument("--gif-width", type=int, default=960, help="Output width for inline-playable animated GIFs.")
    ap.add_argument("--gif-fps", type=int, default=12, help="Frame rate for animated GIFs (default 12fps on-2s).")
    ap.add_argument("--crf", type=int, default=22, help="H.264 CRF quality for side-by-side MP4s.")
    ap.add_argument("--apply-post", action="store_true", help="Run painterly_post on --inputs and compare Before vs After.")
    ap.add_argument("--preset", default="default", choices=sorted(POST_PRESETS.keys()))
    ap.add_argument("--post-params", default=None, help="Optional JSON file overriding painterly_post params.")
    ap.add_argument("--diff-gain", type=float, default=16.0, help="Amplification factor for difference heatmaps.")
    ap.add_argument("--panel-width", type=int, default=620, help="Top panel width for comparison sheets.")
    ap.add_argument("--out-dir", required=True, help="Output directory for scorecard.json and comparison sheets.")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard: Dict[str, Any] = {"mode": None}

    if args.before and args.after:
        scorecard["mode"] = "pair"
        b_img = load_rgb_u8(args.before)
        a_img = load_rgb_u8(args.after)
        lbl = Path(args.before).stem
        pair_res = evaluate_pair(b_img, a_img, name=lbl)
        sheet_path = build_pair_comparison_sheet(
            b_img, a_img, out_dir / f"{lbl}_comparison.png",
            label=lbl, pair_metrics=pair_res, gain=args.diff_gain, panel_w=args.panel_width,
        )
        scorecard["pairs"] = [pair_res]
        scorecard["artifacts"] = {"comparison_sheets": [str(sheet_path)]}
        scorecard["summary"] = {
            "num_pairs": 1,
            "forbidden_color_warnings": 0 if pair_res["after"]["palette_audit"]["ok"] else 1,
            "all_palette_ok": bool(pair_res["after"]["palette_audit"]["ok"]),
        }

    elif args.inputs and args.apply_post:
        scorecard["mode"] = "batch_apply_post"
        cfg: PainterlyPostParams = (
            load_post_params_json(args.post_params, base_preset=args.preset)
            if args.post_params
            else get_post_preset(args.preset)
        )
        scorecard["post_preset"] = args.preset
        scorecard["post_params"] = cfg.to_dict()

        pair_results = []
        overview_items = []
        sheet_paths = []
        warnings = 0

        for idx, inp in enumerate(args.inputs):
            in_path = Path(inp)
            lbl = in_path.stem
            before_img = load_rgb_u8(in_path)
            after_img, post_info = apply_painterly_post(before_img, cfg, frame_idx=idx * 2)

            pair_res = evaluate_pair(before_img, after_img, name=lbl)
            pair_res["source_path"] = str(in_path)
            pair_res["post_info"] = {
                "resolved_sky_id": post_info["resolved_sky_id"],
                "sky_name": post_info.get("sky_name"),
                "scene_lighting_mode": post_info.get("scene_lighting_mode"),
                "horizon_detected": bool(post_info.get("horizon_detected", False)),
                "paper_state": post_info["paper_state"],
                "used_depth": post_info["used_depth"],
            }
            if not pair_res["after"]["palette_audit"]["ok"]:
                warnings += 1

            sheet_p = build_pair_comparison_sheet(
                before_img, after_img, out_dir / f"{lbl}_comparison.png",
                label=lbl, pair_metrics=pair_res, gain=args.diff_gain, panel_w=args.panel_width,
            )
            sheet_paths.append(sheet_p.name)
            pair_results.append(pair_res)
            overview_items.append((lbl, before_img, after_img))

        ov_path = build_overview_sheet(
            overview_items, out_dir / "anchors_before_after_overview.png",
            panel_w=min(args.panel_width, 560),
        )
        scorecard["pairs"] = pair_results
        scorecard["artifacts"] = {
            "overview_sheet": ov_path.name,
            "comparison_sheets": sheet_paths,
        }
        scorecard["summary"] = {
            "num_pairs": len(pair_results),
            "forbidden_color_warnings": warnings,
            "all_palette_ok": warnings == 0,
            "mean_mae_rgb": round(float(np.mean([p["delta"]["mae_rgb"] for p in pair_results])), 6),
            "mean_micro_texture_delta_pct": round(
                float(np.mean([p["delta"]["micro_texture_delta_pct"] for p in pair_results])), 3
            ),
            "sat_mean_delta_pct": round(
                float(np.mean([p["delta"]["sat_mean_delta_pct"] for p in pair_results])), 3
            ),
            "mean_edge_coherence_before": round(
                float(np.mean([p["before"]["texture_and_brushwork"]["edge_coherence"] for p in pair_results])), 5
            ),
            "mean_edge_coherence_after": round(
                float(np.mean([p["after"]["texture_and_brushwork"]["edge_coherence"] for p in pair_results])), 5
            ),
            "horizon_detected": {
                p["name"]: bool(p["post_info"]["horizon_detected"]) for p in pair_results
            },
            "scene_lighting_mode": {
                p["name"]: p["post_info"]["scene_lighting_mode"] for p in pair_results
            },
        }

    elif args.sequence_dir:
        scorecard["mode"] = "sequence"
        seq_dir = Path(args.sequence_dir)
        exts = {".png", ".jpg", ".jpeg"}
        files = sorted(p for p in seq_dir.iterdir() if p.suffix.lower() in exts)
        imgs = [load_rgb_u8(p) for p in files]
        seq_res = evaluate_sequence(imgs, names=[p.name for p in files])
        scorecard.update(seq_res)

    elif args.video and args.clip:
        scorecard["mode"] = "animated_clips"
        cfg = (
            load_post_params_json(args.post_params, base_preset=args.preset)
            if args.post_params
            else get_post_preset(args.preset)
        )
        scorecard["post_preset"] = args.preset
        scorecard["post_params"] = cfg.to_dict()

        clip_reports = []
        for spec in args.clip:
            parts = spec.split(":")
            if len(parts) < 3:
                ap.error(f"Invalid --clip spec '{spec}'. Expected 'name:start_frame:num_frames[:title]'.")
            cname = parts[0].strip()
            sframe = int(parts[1])
            nframes = int(parts[2])
            ctitle = parts[3].strip() if len(parts) > 3 else cname
            rep = render_before_after_clip(
                video_path=args.video,
                start_frame=sframe,
                num_frames=nframes,
                out_dir=out_dir,
                clip_name=cname,
                cfg=cfg,
                clip_title=ctitle,
                mp4_width=args.mp4_width,
                gif_width=args.gif_width,
                gif_fps=args.gif_fps,
                crf=args.crf,
            )
            clip_reports.append(rep)

        total_frames = sum(r["num_frames"] for r in clip_reports)
        total_warnings = sum(r["temporal_stability"]["forbidden_color_warnings"] for r in clip_reports)
        total_mode_flips = sum(r["temporal_stability"]["lighting_mode_flips"] for r in clip_reports)
        total_hz_flips = sum(r["temporal_stability"]["horizon_flips"] for r in clip_reports)
        scorecard["clips"] = clip_reports
        scorecard["summary"] = {
            "num_clips": len(clip_reports),
            "total_frames_audited": total_frames,
            "forbidden_color_warnings": total_warnings,
            "all_palette_ok": total_warnings == 0,
            "total_lighting_mode_flips": total_mode_flips,
            "total_horizon_flips": total_hz_flips,
            "all_clips_flicker_free": all(r["temporal_stability"]["temporal_flicker_free"] for r in clip_reports),
            "mean_temporal_delta_ratio_luma": round(
                float(np.mean([r["temporal_stability"]["temporal_delta_ratio_luma"] for r in clip_reports])), 4
            ),
            "mean_temporal_delta_ratio_chroma": round(
                float(np.mean([r["temporal_stability"]["temporal_delta_ratio_chroma"] for r in clip_reports])), 4
            ),
        }
        review_path = out_dir / "temporal_review.json"
        with open(review_path, "w", encoding="utf-8") as f:
            json.dump(scorecard, f, indent=2, ensure_ascii=False)
        print(f"Wrote temporal review -> {review_path}")
        print(json.dumps(scorecard["summary"], indent=2))
        return 0

    elif args.input:
        scorecard["mode"] = "single_frame"
        in_path = Path(args.input)
        img = load_rgb_u8(in_path)
        res = evaluate_frame(img, name=in_path.stem)
        scorecard["frame"] = res
        scorecard["summary"] = {
            "forbidden_color_warnings": 0 if res["palette_audit"]["ok"] else 1,
            "all_palette_ok": bool(res["palette_audit"]["ok"]),
        }

    else:
        ap.error("Specify one of: --input, (--before and --after), (--inputs with --apply-post), or --sequence-dir.")

    scorecard_path = out_dir / "scorecard.json"
    with open(scorecard_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2, ensure_ascii=False)
    print(f"Wrote visual self-review scorecard -> {scorecard_path}")
    print(json.dumps(scorecard.get("summary", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
