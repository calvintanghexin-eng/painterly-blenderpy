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
