"""Section 3 color palette, 5 skies, aerial perspective, and strict color-boundary checks."""
import numpy as np


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


# Core palette (Section 3.2)
GRASS_BRIGHT = hex_to_rgb("#C9D46A")
GRASS_MID    = hex_to_rgb("#9CAE4C")
GRASS_DARK   = hex_to_rgb("#5F7838")
GRASS_FAR    = hex_to_rgb("#AEBB76")
FLOWER_WHITE = hex_to_rgb("#F1EEE4")
FLOWER_CORE  = hex_to_rgb("#E6D9A8")
TREE_TRUNK   = hex_to_rgb("#5A4E44")
PAPER_COLOR  = hex_to_rgb("#EFEBE1")
MOON_BLUE      = hex_to_rgb("#24397A")
INK_NIGHT_CORE = hex_to_rgb("#6894EE")  # Round S4c: matte cobalt watercolor ink (pops clearly over BOTH Sky 4 & Sky 5, zero neon/cyan!)
INK_NIGHT_RIM  = hex_to_rgb("#21419A")  # Round S4c: soft pooled ultramarine watercolor capillary edge
PLACEHOLDER_GREY = hex_to_rgb("#525763")
WARM_SUN_CREAM  = hex_to_rgb("#F4E6BE")  # Track 1: warm sunlit cream-ochre highlight target (zero pink/cyan)
COOL_PERIWINKLE = hex_to_rgb("#5A72A8")  # Track 1: cool periwinkle-slate shadow target (zero cyan/black)

# Canopy: same 3 grass tiers, darkened one step toward moonlit blue (never black/grey)
CANOPY_BRIGHT = GRASS_BRIGHT * 0.78 + MOON_BLUE * 0.14
CANOPY_MID    = GRASS_MID * 0.74 + MOON_BLUE * 0.18
CANOPY_DARK   = GRASS_DARK * 0.68 + MOON_BLUE * 0.25

# Five skies (1-indexed keys 1..5)
SKIES = {
    1: {
        "name": "EarlySummerClearBlue",
        "zenith":      hex_to_rgb("#6592C8"),  # static_01 restrained airy Swedish summer blue
        "mid_sky":     hex_to_rgb("#9EBCD9"),
        "horizon":     hex_to_rgb("#DCE6EE"),
        "cloud_light": hex_to_rgb("#F4F1E8"),  # warm sunlit cream gouache
        "cloud_dark":  hex_to_rgb("#A9B7D2"),  # sculptural cool periwinkle-slate cloud underside
        "sea_line":    hex_to_rgb("#E6EEF3"),
        "sun_dir":     np.array([-0.58, -0.58, 0.57], dtype=np.float32),
        "grass_tint":  np.array([1.00, 1.00, 1.00], dtype=np.float32),
        "ambient_mix": 0.0,
    },
    2: {
        "name": "AfternoonWarmGold",
        "zenith":      hex_to_rgb("#96BCDE"),  # airy Swedish afternoon upper sky
        "mid_sky":     hex_to_rgb("#FAF2D6"),  # luminous warm cream-ivory sunlit bridge (ZERO grey midpoint!)
        "horizon":     hex_to_rgb("#FDE18E"),  # clean glowing pale golden afternoon sunlight
        "cloud_light": hex_to_rgb("#FFFBF0"),
        "cloud_dark":  hex_to_rgb("#E4D2AE"),  # sunlit warm cream-ochre cloud underside
        "sea_line":    hex_to_rgb("#FCE69A"),
        "sun_dir":     np.array([-0.78, -0.45, 0.34], dtype=np.float32),
        "grass_tint":  np.array([1.22, 1.06, 0.62], dtype=np.float32),
        "ambient_mix": 0.16,
    },
    3: {
        "name": "DuskTwilightPurple",
        "zenith":      hex_to_rgb("#3B4677"),  # cool grey-violet infused with moonlit blue (ZERO pink!)
        "mid_sky":     hex_to_rgb("#56608C"),
        "horizon":     hex_to_rgb("#DF9F69"),
        "cloud_light": hex_to_rgb("#ECC596"),
        "cloud_dark":  hex_to_rgb("#485784"),
        "sea_line":    hex_to_rgb("#E7B17F"),
        "sun_dir":     np.array([-0.96, -0.18, 0.14], dtype=np.float32),
        "grass_tint":  np.array([0.80, 0.74, 0.72], dtype=np.float32),
        "ambient_mix": 0.38,
    },
    4: {
        "name": "WhiteNightDeepBlue",
        "zenith":      hex_to_rgb("#30559C"),  # Round S4c: luminous Nordic White Night cobalt-periwinkle (2 steps lighter than Sky 5!)
        "mid_sky":     hex_to_rgb("#446CB4"),
        "horizon":     hex_to_rgb("#6F92D2"),
        "cloud_light": hex_to_rgb("#5479BF"),  # soft luminous White Night clouds
        "cloud_dark":  hex_to_rgb("#34579D"),
        "sea_line":    hex_to_rgb("#7A9CD8"),
        "sun_dir":     np.array([-0.60, -0.50, 0.40], dtype=np.float32),
        "grass_tint":  np.array([0.42, 0.52, 0.74], dtype=np.float32),
        "ambient_mix": 0.64,
    },
    5: {
        "name": "DeepestBlue",
        "zenith":      hex_to_rgb("#112558"),  # Round S4c: deep transparent midnight ultramarine (clearly deeper than Sky 4, NOT black!)
        "mid_sky":     hex_to_rgb("#1B3472"),
        "horizon":     hex_to_rgb("#325096"),
        "cloud_light": hex_to_rgb("#243E7D"),  # quiet deep-blue clouds melting into midnight sky
        "cloud_dark":  hex_to_rgb("#14295E"),
        "sea_line":    hex_to_rgb("#3A589E"),
        "sun_dir":     np.array([-0.60, -0.50, 0.40], dtype=np.float32),
        "grass_tint":  np.array([0.24, 0.34, 0.58], dtype=np.float32),
        "ambient_mix": 0.82,
    },
}


def get_sky(sky_id: int) -> dict:
    return SKIES[int(sky_id)]


def blend_skies(sky_a: int, sky_b: int, t: float) -> dict:
    """Linearly interpolate two sky configs (used during F5 sky transitions)."""
    t = float(np.clip(t, 0.0, 1.0))
    a = SKIES[int(sky_a)]
    b = SKIES[int(sky_b)]
    out = {"name": f"{a['name']}->{b['name']}"}
    for k in ("zenith", "mid_sky", "horizon", "cloud_light", "cloud_dark", "sea_line", "sun_dir", "grass_tint"):
        out[k] = a[k] * (1.0 - t) + b[k] * t
    out["sun_dir"] = out["sun_dir"] / (np.linalg.norm(out["sun_dir"]) + 1e-8)
    out["ambient_mix"] = a["ambient_mix"] * (1.0 - t) + b["ambient_mix"] * t
    return out


def shade_toward_moonblue(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Darken a color by shifting toward moonlit blue instead of black/grey."""
    return rgb * (1.0 - amount) + MOON_BLUE * (amount * 0.72)


def apply_painterly_temp_shift(col: np.ndarray, val_mod, temp_strength: float = 0.36,
                               min_val: float = 0.035, max_val: float = 0.96) -> np.ndarray:
    """Track 1: Painterly warm/cool hue-shifted value modulation (replaces flat scalar RGB scaling).
    - Positive val_mod -> lifts toward sunlit warm cream-ochre (WARM_SUN_CREAM)
    - Negative val_mod -> deepens toward cool periwinkle / moonlit blue (COOL_PERIWINKLE / MOON_BLUE)
    - Foliage green cyan-guard: prevents green shadows from drifting into forbidden cyan/teal (hue 145-198 deg).
    - When temp_strength <= 0, falls back to exact legacy scalar luminance modulation.
    Supports col shape (3,) or (..., 3) and scalar or broadcastable val_mod.
    """
    vm = np.asarray(val_mod, dtype=np.float32)
    c = np.asarray(col, dtype=np.float32)
    if c.ndim == 1:
        vm_b = vm
    else:
        vm_b = vm[..., None] if vm.ndim < c.ndim else vm

    if temp_strength <= 1e-5:
        return np.clip(c * (1.0 + vm_b), min_val, max_val).astype(np.float32)

    pos = np.maximum(vm_b, 0.0)
    neg = np.maximum(-vm_b, 0.0)
    ts = float(np.clip(temp_strength, 0.0, 1.0))

    # 1) Warm sunlit highlight shift: subtle luminance lift + cream-ochre warmth
    warm_w = np.clip(pos * (0.68 * ts), 0.0, 0.55)
    out = c * (1.0 + pos * (1.0 - 0.35 * ts)) + (WARM_SUN_CREAM - c) * warm_w

    # 2) Cool shadow trough shift: deepen luminance while nudging toward periwinkle / moon-blue
    # For foliage greens (G > R and G > B), blend shadow target toward olive-moss so B never overtakes R -> zero cyan!
    is_green = (c[..., 1] > c[..., 0] + 0.015) & (c[..., 1] > c[..., 2] + 0.025)
    cool_target_std = MOON_BLUE * 0.58 + COOL_PERIWINKLE * 0.42
    cool_target_fol = GRASS_DARK * 0.72 + MOON_BLUE * 0.28
    if c.ndim == 1:
        cool_tgt = cool_target_fol if bool(is_green) else cool_target_std
    else:
        cool_tgt = np.where(is_green[..., None], cool_target_fol, cool_target_std)

    cool_w = np.clip(neg * (0.78 * ts), 0.0, 0.62)
    out = out * (1.0 - neg * (1.0 - 0.30 * ts)) * (1.0 - cool_w) + cool_tgt * cool_w

    # Strict foliage cyan-guard: whenever G is dominant, keep B <= max(R * 0.90, c[..., 2])
    if c.ndim == 1:
        if out[1] > out[0] and out[1] > out[2]:
            b_cap = max(float(out[0]) * 0.90, float(c[2]))
            if out[2] > b_cap:
                out[2] = b_cap
    else:
        g_dom = (out[..., 1] > out[..., 0]) & (out[..., 1] > out[..., 2])
        if np.any(g_dom):
            b_cap = np.maximum(out[..., 0] * 0.90, c[..., 2])
            out[..., 2] = np.where(g_dom, np.minimum(out[..., 2], b_cap), out[..., 2])

    return np.clip(out, min_val, max_val).astype(np.float32)


def capillary_rim_darken(col: np.ndarray, rim_weight: np.ndarray,
                         temp_strength: float = 0.36) -> np.ndarray:
    """Track 1: Subtle watercolor/gouache capillary pigment pooling along stroke boundaries."""
    return apply_painterly_temp_shift(col, -np.asarray(rim_weight, dtype=np.float32), temp_strength=temp_strength)


def grass_color_for_sky(base_rgb: np.ndarray, sky: dict, cloud_shadow: float = 0.0) -> np.ndarray:
    """Adjust grass color for sky mood and cloud shadow (strictly avoiding cyan shift)."""
    c = base_rgb.copy()
    if cloud_shadow > 0.0:
        dark_target = GRASS_DARK * 0.86 + MOON_BLUE * 0.14
        c = c * (1.0 - 0.65 * cloud_shadow) + dark_target * (0.65 * cloud_shadow)
    mix = sky["ambient_mix"]
    if mix > 0.0:
        warm_olive = base_rgb * sky["grass_tint"]
        warm_olive[2] = min(warm_olive[2], warm_olive[0] * 0.85)
        night_indigo = sky["zenith"] * 0.56 + np.array([0.055, 0.058, 0.095], dtype=np.float32)
        if mix < 0.45:
            # Round S4f: Sky 2 Afternoon Warm Gold genuinely bathes meadow grass in sunlit golden-olive harmony!
            if sky["grass_tint"][0] > 1.03:
                w_gold = float(np.clip((sky["grass_tint"][0] - 1.03) / 0.19, 0.0, 1.0))
                gold_lift = np.array([0.055, 0.032, -0.025], dtype=np.float32) * w_gold
                c = c * (1.0 - 0.78 * w_gold) + (warm_olive + gold_lift) * (0.78 * w_gold)
            else:
                c = c * (1.0 - mix * 0.7) + (warm_olive * 0.78) * (mix * 0.7)
        else:
            nt_t = np.clip((mix - 0.45) / 0.35, 0.0, 1.0)
            c = (warm_olive * 0.65) * (1.0 - nt_t) + night_indigo * nt_t
            if c[2] > c[0]:
                c[1] = min(c[1], c[0] + 0.35 * (c[2] - c[0]))
    else:
        c = c * sky["grass_tint"]
    return np.clip(c, 0.04, 0.96)


def apply_aerial_perspective(rgb: np.ndarray, dist: np.ndarray, sky: dict,
                             near_start: float = 35.0, far_scale: float = 320.0,
                             max_fade: float = 0.78) -> np.ndarray:
    """Fade distant colors toward sky horizon (Section 3.2 aerial perspective)."""
    fade = np.clip((dist - near_start) / far_scale, 0.0, 1.0)
    fade = (1.0 - np.exp(-2.2 * fade)) * max_fade
    if np.ndim(dist) > 0:
        fade = fade[..., None]
    return rgb * (1.0 - fade) + sky["horizon"] * fade


def jitter_green_yellow_only(rgb: np.ndarray, u_rand: np.ndarray) -> np.ndarray:
    """Section 3.2: +/-3% brightness jitter; green random shift ONLY toward yellow, never blue."""
    luma_shift = 1.0 + 0.03 * u_rand
    out = rgb * luma_shift[..., None]
    warm = np.maximum(u_rand, 0.0) * 0.025
    out[..., 0] += warm * 0.85
    out[..., 1] += warm * 0.55
    out[..., 2] -= warm * 0.35
    return np.clip(out, 0.04, 0.96)


def sky_gradient_color(elev_rad: np.ndarray, sky: dict) -> np.ndarray:
    """Two-band vertical sky gradient (horizon -> mid_sky @ 24 deg -> zenith @ 90 deg).
    Guarantees Sky 3 warm orange stays strictly below ~20 deg horizon while upper sky stays
    100% cool grey-violet / moonlit blue with ZERO pink RGB midpoint!
    """
    el_deg = np.degrees(np.clip(elev_rad, 0.0, np.pi * 0.5))
    mid = sky.get("mid_sky", 0.5 * (sky["horizon"] + sky["zenith"]))
    # Lower band: 0 deg -> 24 deg (smooth ease from horizon to mid_sky)
    t_lo = np.clip(el_deg / 24.0, 0.0, 1.0)
    t_lo = t_lo * t_lo * (3.0 - 2.0 * t_lo)
    # Upper band: 24 deg -> 90 deg (smooth curve from mid_sky to zenith)
    t_hi = np.clip((el_deg - 24.0) / 66.0, 0.0, 1.0)
    t_hi = np.power(t_hi, 0.78)
    if np.ndim(el_deg) > 0:
        c_lo = sky["horizon"][None, ...] * (1.0 - t_lo[..., None]) + mid[None, ...] * t_lo[..., None]
        c_hi = mid[None, ...] * (1.0 - t_hi[..., None]) + sky["zenith"][None, ...] * t_hi[..., None]
        return np.where((el_deg <= 24.0)[..., None], c_lo, c_hi)
    else:
        if el_deg <= 24.0:
            return sky["horizon"] * (1.0 - t_lo) + mid * t_lo
        return mid * (1.0 - t_hi) + sky["zenith"] * t_hi


def check_forbidden_colors(img_rgb: np.ndarray) -> dict:
    """Audit rendered float32 RGB image [H,W,3] in [0,1] for Section 3.1 forbidden colors."""
    r, g, b = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / (cmax + 1e-6), 0.0)

    hue = np.zeros_like(cmax)
    mask = delta > 1e-5
    mr = mask & (cmax == r)
    mg = mask & (cmax == g) & (~mr)
    mb = mask & (~mr) & (~mg)
    hue[mr] = (60.0 * (((g[mr] - b[mr]) / delta[mr]) % 6.0))
    hue[mg] = (60.0 * (((b[mg] - r[mg]) / delta[mg]) + 2.0))
    hue[mb] = (60.0 * (((r[mb] - g[mb]) / delta[mb]) + 4.0))

    total = img_rgb.shape[0] * img_rgb.shape[1]
    pink_magenta = np.sum((sat > 0.18) & ((hue >= 292.0) & (hue <= 355.0))) / total
    cyan_teal = np.sum((sat > 0.16) & ((hue >= 145.0) & (hue <= 198.0))) / total
    pure_black = np.sum(cmax < 0.02) / total
    pure_white = np.sum(cmin > 0.985) / total

    return {
        "pink_magenta_pct": float(pink_magenta * 100.0),
        "cyan_teal_pct": float(cyan_teal * 100.0),
        "pure_black_pct": float(pure_black * 100.0),
        "pure_white_pct": float(pure_white * 100.0),
        "min_val": float(img_rgb.min()),
        "max_val": float(img_rgb.max()),
        "ok": bool(pink_magenta < 0.001 and cyan_teal < 0.001 and pure_black < 0.001 and pure_white < 0.001),
    }
