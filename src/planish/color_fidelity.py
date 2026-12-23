"""Pure-Python wide-gamut CSS color parsing, CIEDE2000, and effect/motion parity."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

_HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_FUNC_COLOR_RE = re.compile(r"^([a-zA-Z0-9_-]+)\((.*)\)$", re.DOTALL)
_NUMBER_OR_PCT_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(%|deg|rad|grad|turn)?$", re.IGNORECASE)
_DURATION_RE = re.compile(r"([0-9]*\.?[0-9]+)\s*(ms|s)\b", re.IGNORECASE)


def _clamp_unit(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _linear_to_srgb_channel(linear_value: float) -> float:
    clamped = _clamp_unit(linear_value)
    if clamped <= 0.0031308:
        return 12.92 * clamped
    return 1.055 * (clamped ** (1.0 / 2.4)) - 0.055


def _srgb_channel_to_linear(srgb_value: float) -> float:
    clamped = _clamp_unit(srgb_value)
    if clamped <= 0.04045:
        return clamped / 12.92
    return ((clamped + 0.055) / 1.055) ** 2.4


def _linear_rgb_to_srgb_bytes(linear_red: float, linear_green: float, linear_blue: float) -> tuple[int, int, int]:
    return (
        int(round(_linear_to_srgb_channel(linear_red) * 255.0)),
        int(round(_linear_to_srgb_channel(linear_green) * 255.0)),
        int(round(_linear_to_srgb_channel(linear_blue) * 255.0)),
    )


def _parse_numeric_token(token: str, percent_scale: float = 1.0) -> float | None:
    cleaned = token.strip()
    if cleaned.lower() == "none":
        return 0.0
    matched = _NUMBER_OR_PCT_RE.match(cleaned)
    if not matched:
        return None
    numeric_value = float(matched.group(1))
    unit = (matched.group(2) or "").lower()
    if unit == "%":
        return (numeric_value / 100.0) * percent_scale
    return numeric_value


def _parse_hue_degrees(token: str) -> float | None:
    cleaned = token.strip()
    if cleaned.lower() == "none":
        return 0.0
    matched = _NUMBER_OR_PCT_RE.match(cleaned)
    if not matched:
        return None
    numeric_value = float(matched.group(1))
    unit = (matched.group(2) or "deg").lower()
    if unit == "deg" or unit == "":
        return numeric_value % 360.0
    if unit == "rad":
        return math.degrees(numeric_value) % 360.0
    if unit == "grad":
        return (numeric_value * 0.9) % 360.0
    if unit == "turn":
        return (numeric_value * 360.0) % 360.0
    return None


def _split_color_components(argument_text: str) -> tuple[list[str], str | None]:
    stripped = argument_text.strip()
    alpha_token: str | None = None
    if "/" in stripped:
        main_part, alpha_part = stripped.split("/", 1)
        alpha_token = alpha_part.strip()
    else:
        main_part = stripped
    if "," in main_part:
        tokens = [piece.strip() for piece in main_part.split(",") if piece.strip()]
        if alpha_token is None and len(tokens) == 4:
            alpha_token = tokens.pop()
    else:
        tokens = [piece.strip() for piece in main_part.split() if piece.strip()]
    return tokens, alpha_token


def _oklab_to_srgb(lightness: float, axis_a: float, axis_b: float) -> tuple[int, int, int]:
    lms_l = (lightness + 0.3963377774 * axis_a + 0.2158037573 * axis_b) ** 3
    lms_m = (lightness - 0.1055613458 * axis_a - 0.0638541728 * axis_b) ** 3
    lms_s = (lightness - 0.0894841775 * axis_a - 1.2914855480 * axis_b) ** 3
    linear_red = +4.0767416621 * lms_l - 3.3077115913 * lms_m + 0.2309699292 * lms_s
    linear_green = -1.2684380046 * lms_l + 2.6097574011 * lms_m - 0.3413193965 * lms_s
    linear_blue = -0.0041960863 * lms_l - 0.7034186147 * lms_m + 1.7076147010 * lms_s
    return _linear_rgb_to_srgb_bytes(linear_red, linear_green, linear_blue)


def _cie_lab_d50_to_srgb(lightness: float, axis_a: float, axis_b: float) -> tuple[int, int, int]:
    kappa = 24389.0 / 27.0
    epsilon = 216.0 / 24389.0
    factor_y = (lightness + 16.0) / 116.0
    factor_x = factor_y + (axis_a / 500.0)
    factor_z = factor_y - (axis_b / 200.0)

    def _inv_f(value: float) -> float:
        cubed = value**3
        return cubed if cubed > epsilon else (116.0 * value - 16.0) / kappa

    xyz_d50_x = _inv_f(factor_x) * 0.96422
    xyz_d50_y = ((lightness / kappa) if lightness <= kappa * epsilon else factor_y**3) * 1.0
    xyz_d50_z = _inv_f(factor_z) * 0.82521

    # Bradford chromatic adaptation D50 -> D65.
    xyz_d65_x = 0.9555766 * xyz_d50_x - 0.0230393 * xyz_d50_y + 0.0631636 * xyz_d50_z
    xyz_d65_y = -0.0282895 * xyz_d50_x + 1.0099416 * xyz_d50_y + 0.0210077 * xyz_d50_z
    xyz_d65_z = 0.0122982 * xyz_d50_x - 0.0204830 * xyz_d50_y + 1.3299098 * xyz_d50_z

    linear_red = +3.2404542 * xyz_d65_x - 1.5371385 * xyz_d65_y - 0.4985314 * xyz_d65_z
    linear_green = -0.9692660 * xyz_d65_x + 1.8760108 * xyz_d65_y + 0.0415560 * xyz_d65_z
    linear_blue = +0.0556434 * xyz_d65_x - 0.2040259 * xyz_d65_y + 1.0572252 * xyz_d65_z
    return _linear_rgb_to_srgb_bytes(linear_red, linear_green, linear_blue)


def _display_p3_to_srgb(red_p3: float, green_p3: float, blue_p3: float) -> tuple[int, int, int]:
    lin_p3_r = _srgb_channel_to_linear(red_p3)
    lin_p3_g = _srgb_channel_to_linear(green_p3)
    lin_p3_b = _srgb_channel_to_linear(blue_p3)
    # Display-P3 -> linear sRGB exact combined matrix (D65 whitepoint).
    linear_red = 1.2249401 * lin_p3_r - 0.2249402 * lin_p3_g + 0.0 * lin_p3_b
    linear_green = -0.0420570 * lin_p3_r + 1.0420571 * lin_p3_g + 0.0 * lin_p3_b
    linear_blue = -0.0196376 * lin_p3_r - 0.0786361 * lin_p3_g + 1.0982735 * lin_p3_b
    return _linear_rgb_to_srgb_bytes(linear_red, linear_green, linear_blue)


def parse_css_color_to_srgb(color_text: str) -> tuple[int, int, int, float] | None:
    """Parse hex, rgb/rgba, oklab, oklch, lab, lch, color(display-p3/srgb) to (R, G, B, alpha)."""
    cleaned = str(color_text or "").strip().lower()
    if not cleaned:
        return None
    if cleaned == "transparent":
        return (0, 0, 0, 0.0)
    if cleaned == "white":
        return (255, 255, 255, 1.0)
    if cleaned == "black":
        return (0, 0, 0, 1.0)

    hex_matched = _HEX_COLOR_RE.match(cleaned)
    if hex_matched:
        digits = hex_matched.group(1)
        if len(digits) in (3, 4):
            expanded = "".join(character * 2 for character in digits)
        else:
            expanded = digits
        red = int(expanded[0:2], 16)
        green = int(expanded[2:4], 16)
        blue = int(expanded[4:6], 16)
        alpha = int(expanded[6:8], 16) / 255.0 if len(expanded) == 8 else 1.0
        return (red, green, blue, alpha)

    func_matched = _FUNC_COLOR_RE.match(cleaned)
    if not func_matched:
        return None
    function_name = func_matched.group(1).lower()
    tokens, alpha_token = _split_color_components(func_matched.group(2))
    alpha = 1.0
    if alpha_token is not None:
        parsed_alpha = _parse_numeric_token(alpha_token, percent_scale=1.0)
        if parsed_alpha is None:
            return None
        alpha = _clamp_unit(parsed_alpha)

    if function_name in ("rgb", "rgba"):
        if len(tokens) != 3:
            return None
        channels = [_parse_numeric_token(token, percent_scale=255.0) for token in tokens]
        if any(channel is None for channel in channels):
            return None
        red = int(round(max(0.0, min(255.0, float(channels[0])))))
        green = int(round(max(0.0, min(255.0, float(channels[1])))))
        blue = int(round(max(0.0, min(255.0, float(channels[2])))))
        return (red, green, blue, alpha)

    if function_name == "oklab":
        if len(tokens) != 3:
            return None
        lightness = _parse_numeric_token(tokens[0], percent_scale=1.0)
        axis_a = _parse_numeric_token(tokens[1], percent_scale=0.4)
        axis_b = _parse_numeric_token(tokens[2], percent_scale=0.4)
        if lightness is None or axis_a is None or axis_b is None:
            return None
        red, green, blue = _oklab_to_srgb(lightness, axis_a, axis_b)
        return (red, green, blue, alpha)

    if function_name == "oklch":
        if len(tokens) != 3:
            return None
        lightness = _parse_numeric_token(tokens[0], percent_scale=1.0)
        chroma = _parse_numeric_token(tokens[1], percent_scale=0.4)
        hue_deg = _parse_hue_degrees(tokens[2])
        if lightness is None or chroma is None or hue_deg is None:
            return None
        hue_rad = math.radians(hue_deg)
        red, green, blue = _oklab_to_srgb(lightness, chroma * math.cos(hue_rad), chroma * math.sin(hue_rad))
        return (red, green, blue, alpha)

    if function_name == "lab":
        if len(tokens) != 3:
            return None
        lightness = _parse_numeric_token(tokens[0], percent_scale=100.0)
        axis_a = _parse_numeric_token(tokens[1], percent_scale=125.0)
        axis_b = _parse_numeric_token(tokens[2], percent_scale=125.0)
        if lightness is None or axis_a is None or axis_b is None:
            return None
        red, green, blue = _cie_lab_d50_to_srgb(lightness, axis_a, axis_b)
        return (red, green, blue, alpha)

    if function_name == "lch":
        if len(tokens) != 3:
            return None
        lightness = _parse_numeric_token(tokens[0], percent_scale=100.0)
        chroma = _parse_numeric_token(tokens[1], percent_scale=150.0)
        hue_deg = _parse_hue_degrees(tokens[2])
        if lightness is None or chroma is None or hue_deg is None:
            return None
        hue_rad = math.radians(hue_deg)
        red, green, blue = _cie_lab_d50_to_srgb(
            lightness, chroma * math.cos(hue_rad), chroma * math.sin(hue_rad)
        )
        return (red, green, blue, alpha)

    if function_name == "color":
        if len(tokens) != 4:
            return None
        colorspace = tokens[0].lower()
        values = [_parse_numeric_token(token, percent_scale=1.0) for token in tokens[1:4]]
        if any(value is None for value in values):
            return None
        first_c, second_c, third_c = float(values[0]), float(values[1]), float(values[2])
        if colorspace == "display-p3":
            red, green, blue = _display_p3_to_srgb(first_c, second_c, third_c)
            return (red, green, blue, alpha)
        if colorspace == "srgb":
            return (
                int(round(_clamp_unit(first_c) * 255.0)),
                int(round(_clamp_unit(second_c) * 255.0)),
                int(round(_clamp_unit(third_c) * 255.0)),
                alpha,
            )
        if colorspace == "srgb-linear":
            red, green, blue = _linear_rgb_to_srgb_bytes(first_c, second_c, third_c)
            return (red, green, blue, alpha)

    return None


def srgb_to_hex(rgb_tuple: tuple[int, int, int]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    """Format an (R, G, B) byte tuple as lowercase #rrggbb."""
    red, green, blue = rgb_tuple
    return f"#{max(0, min(255, int(red))):02x}{max(0, min(255, int(green))):02x}{max(0, min(255, int(blue))):02x}"


def srgb_to_lab(rgb_tuple: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB bytes (0..255) to D65 CIE L*a*b*."""
    lin_r = _srgb_channel_to_linear(rgb_tuple[0] / 255.0)
    lin_g = _srgb_channel_to_linear(rgb_tuple[1] / 255.0)
    lin_b = _srgb_channel_to_linear(rgb_tuple[2] / 255.0)
    xyz_x = (0.4124564 * lin_r + 0.3575761 * lin_g + 0.1804375 * lin_b) / 0.95047
    xyz_y = (0.2126729 * lin_r + 0.7151522 * lin_g + 0.0721750 * lin_b) / 1.00000
    xyz_z = (0.0193339 * lin_r + 0.1191920 * lin_g + 0.9503041 * lin_b) / 1.08883

    def _forward_f(value: float) -> float:
        return value ** (1.0 / 3.0) if value > 0.008856 else (7.787 * value) + (16.0 / 116.0)

    fx = _forward_f(xyz_x)
    fy = _forward_f(xyz_y)
    fz = _forward_f(xyz_z)
    lightness = (116.0 * fy) - 16.0
    axis_a = 500.0 * (fx - fy)
    axis_b = 200.0 * (fy - fz)
    return (lightness, axis_a, axis_b)


def srgb_to_oklch(rgb_tuple: tuple[int, int, int]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    """Format sRGB bytes (0..255) as a CSS oklch(...) string."""
    lin_r = _srgb_channel_to_linear(rgb_tuple[0] / 255.0)
    lin_g = _srgb_channel_to_linear(rgb_tuple[1] / 255.0)
    lin_b = _srgb_channel_to_linear(rgb_tuple[2] / 255.0)
    lms_l = (0.4122214708 * lin_r + 0.5363325363 * lin_g + 0.0514459929 * lin_b) ** (1.0 / 3.0)
    lms_m = (0.2119034982 * lin_r + 0.6806995451 * lin_g + 0.1073969566 * lin_b) ** (1.0 / 3.0)
    lms_s = (0.0883024619 * lin_r + 0.2817188376 * lin_g + 0.6299787005 * lin_b) ** (1.0 / 3.0)
    ok_l = 0.2104542553 * lms_l + 0.7936177850 * lms_m - 0.0040720468 * lms_s
    ok_a = 1.9779984951 * lms_l - 2.4285922050 * lms_m + 0.4505937099 * lms_s
    ok_b = 0.0259040371 * lms_l + 0.7827717662 * lms_m - 0.8086757660 * lms_s
    chroma = math.hypot(ok_a, ok_b)
    hue = math.degrees(math.atan2(ok_b, ok_a)) % 360.0
    if chroma < 0.0005:
        hue = 0.0
    return f"oklch({ok_l * 100.0:.1f}% {chroma:.3f} {hue:.0f})"


def lab_delta_e_2000(
    lab_first: tuple[float, float, float],
    lab_second: tuple[float, float, float],
) -> float:
    """Compute exact CIEDE2000 perceptual difference (Sharma, Wu, Dalal 2005)."""
    light_1, a_1, b_1 = lab_first
    light_2, a_2, b_2 = lab_second

    chroma_1 = math.hypot(a_1, b_1)
    chroma_2 = math.hypot(a_2, b_2)
    chroma_mean = 0.5 * (chroma_1 + chroma_2)
    chroma_mean_7 = chroma_mean**7
    twenty_five_7 = 25.0**7
    factor_g = 0.5 * (1.0 - math.sqrt(chroma_mean_7 / (chroma_mean_7 + twenty_five_7)))

    a_prime_1 = (1.0 + factor_g) * a_1
    a_prime_2 = (1.0 + factor_g) * a_2
    c_prime_1 = math.hypot(a_prime_1, b_1)
    c_prime_2 = math.hypot(a_prime_2, b_2)

    def _hue_prime(a_prime: float, b_val: float) -> float:
        if a_prime == 0.0 and b_val == 0.0:
            return 0.0
        angle = math.degrees(math.atan2(b_val, a_prime))
        return angle + 360.0 if angle < 0.0 else angle

    h_prime_1 = _hue_prime(a_prime_1, b_1)
    h_prime_2 = _hue_prime(a_prime_2, b_2)

    delta_l_prime = light_2 - light_1
    delta_c_prime = c_prime_2 - c_prime_1
    if c_prime_1 * c_prime_2 == 0.0:
        delta_h_prime_deg = 0.0
    else:
        hue_diff = h_prime_2 - h_prime_1
        if abs(hue_diff) <= 180.0:
            delta_h_prime_deg = hue_diff
        elif hue_diff > 180.0:
            delta_h_prime_deg = hue_diff - 360.0
        else:
            delta_h_prime_deg = hue_diff + 360.0
    delta_big_h_prime = 2.0 * math.sqrt(c_prime_1 * c_prime_2) * math.sin(math.radians(0.5 * delta_h_prime_deg))

    l_prime_mean = 0.5 * (light_1 + light_2)
    c_prime_mean = 0.5 * (c_prime_1 + c_prime_2)
    if c_prime_1 * c_prime_2 == 0.0:
        h_prime_mean = h_prime_1 + h_prime_2
    elif abs(h_prime_1 - h_prime_2) <= 180.0:
        h_prime_mean = 0.5 * (h_prime_1 + h_prime_2)
    elif (h_prime_1 + h_prime_2) < 360.0:
        h_prime_mean = 0.5 * (h_prime_1 + h_prime_2 + 360.0)
    else:
        h_prime_mean = 0.5 * (h_prime_1 + h_prime_2 - 360.0)

    term_t = (
        1.0
        - 0.17 * math.cos(math.radians(h_prime_mean - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_prime_mean))
        + 0.32 * math.cos(math.radians(3.0 * h_prime_mean + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_prime_mean - 63.0))
    )
    delta_theta = 30.0 * math.exp(-(((h_prime_mean - 275.0) / 25.0) ** 2))
    c_prime_mean_7 = c_prime_mean**7
    rotation_rc = 2.0 * math.sqrt(c_prime_mean_7 / (c_prime_mean_7 + twenty_five_7))
    l_minus_50_sq = (l_prime_mean - 50.0) ** 2
    scale_sl = 1.0 + (0.015 * l_minus_50_sq) / math.sqrt(20.0 + l_minus_50_sq)
    scale_sc = 1.0 + 0.045 * c_prime_mean
    scale_sh = 1.0 + 0.015 * c_prime_mean * term_t
    rotation_rt = -math.sin(math.radians(2.0 * delta_theta)) * rotation_rc

    ratio_l = delta_l_prime / scale_sl
    ratio_c = delta_c_prime / scale_sc
    ratio_h = delta_big_h_prime / scale_sh
    return float(math.sqrt(ratio_l**2 + ratio_c**2 + ratio_h**2 + rotation_rt * ratio_c * ratio_h))


def delta_e_2000(rgb_first: tuple[int, int, int], rgb_second: tuple[int, int, int]) -> float:
    """Compute CIEDE2000 perceptual difference between two sRGB byte tuples."""
    return lab_delta_e_2000(srgb_to_lab(rgb_first), srgb_to_lab(rgb_second))


def _swatch_rgb(swatch: dict[str, object]) -> tuple[int, int, int] | None:
    raw_rgb = swatch.get("rgb")
    if isinstance(raw_rgb, (list, tuple)) and len(raw_rgb) >= 3:
        return (int(raw_rgb[0]), int(raw_rgb[1]), int(raw_rgb[2]))
    hex_value = swatch.get("hex")
    if isinstance(hex_value, str):
        parsed = parse_css_color_to_srgb(hex_value)
        if parsed is not None:
            return (parsed[0], parsed[1], parsed[2])
    return None


def extract_dominant_palette_from_png(
    png_path: Path,
    max_colors: int = 6,
    merge_delta_e: float = 5.0,
) -> list[dict[str, object]]:
    """Extract area-weighted dominant swatches from a screenshot using median-cut + Delta-E merge."""
    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").resize((320, 200), Image.Resampling.BILINEAR)
    quantized = rgb_image.quantize(colors=12, method=Image.Quantize.MEDIANCUT)
    palette_data = quantized.getpalette() or []
    color_counts = quantized.getcolors(maxcolors=256) or []
    total_pixels = float(sum(count for count, _ in color_counts)) or 1.0

    raw_clusters: list[dict[str, object]] = []
    for count, index in color_counts:
        base_offset = index * 3
        if base_offset + 2 >= len(palette_data):
            continue
        rgb_tuple = (
            int(palette_data[base_offset]),
            int(palette_data[base_offset + 1]),
            int(palette_data[base_offset + 2]),
        )
        raw_clusters.append({"rgb": rgb_tuple, "weight": float(count)})
    raw_clusters.sort(key=lambda entry: float(entry["weight"]), reverse=True)

    merged: list[dict[str, object]] = []
    for cluster in raw_clusters:
        cand_rgb = cluster["rgb"]
        cand_weight = float(cluster["weight"])
        assert isinstance(cand_rgb, tuple)
        matched_bucket: dict[str, object] | None = None
        for bucket in merged:
            bucket_rgb = bucket["rgb"]
            assert isinstance(bucket_rgb, tuple)
            if delta_e_2000(cand_rgb, bucket_rgb) < merge_delta_e:
                matched_bucket = bucket
                break
        if matched_bucket is None:
            merged.append({"rgb": cand_rgb, "weight": cand_weight})
        else:
            old_weight = float(matched_bucket["weight"])
            old_rgb = matched_bucket["rgb"]
            assert isinstance(old_rgb, tuple)
            new_weight = old_weight + cand_weight
            blended_rgb = (
                int(round((old_rgb[0] * old_weight + cand_rgb[0] * cand_weight) / new_weight)),
                int(round((old_rgb[1] * old_weight + cand_rgb[1] * cand_weight) / new_weight)),
                int(round((old_rgb[2] * old_weight + cand_rgb[2] * cand_weight) / new_weight)),
            )
            matched_bucket["rgb"] = blended_rgb
            matched_bucket["weight"] = new_weight

    merged.sort(key=lambda entry: float(entry["weight"]), reverse=True)
    result: list[dict[str, object]] = []
    for bucket in merged[:max_colors]:
        rgb_tuple = bucket["rgb"]
        assert isinstance(rgb_tuple, tuple)
        share = float(bucket["weight"]) / total_pixels
        result.append(
            {
                "hex": srgb_to_hex(rgb_tuple),
                "rgb": list(rgb_tuple),
                "oklch": srgb_to_oklch(rgb_tuple),
                "share": round(share, 4),
            }
        )
    return result


def compute_palette_delta_e(
    reference_swatches: list[dict[str, object]],
    candidate_swatches: list[dict[str, object]],
) -> dict[str, object]:
    """Compute area-weighted recall/precision/symmetric CIEDE2000 between two palettes."""
    ref_items: list[tuple[tuple[int, int, int], str, float]] = []
    for entry in reference_swatches:
        rgb_tuple = _swatch_rgb(entry)
        if rgb_tuple is None:
            continue
        weight = max(0.0, float(entry.get("share", 1.0)))
        if weight > 0.0:
            ref_items.append((rgb_tuple, srgb_to_hex(rgb_tuple), weight))

    cand_items: list[tuple[tuple[int, int, int], str, float]] = []
    for entry in candidate_swatches:
        rgb_tuple = _swatch_rgb(entry)
        if rgb_tuple is None:
            continue
        weight = max(0.0, float(entry.get("share", 1.0)))
        if weight > 0.0:
            cand_items.append((rgb_tuple, srgb_to_hex(rgb_tuple), weight))

    if not ref_items or not cand_items:
        return {
            "recall_de2000": 100.0,
            "precision_de2000": 100.0,
            "symmetric_de2000": 100.0,
            "max_ref_de2000": 100.0,
            "worst_gaps": [],
        }

    ref_total = sum(weight for _, _, weight in ref_items)
    cand_total = sum(weight for _, _, weight in cand_items)

    recall_sum = 0.0
    max_ref_de = 0.0
    gaps: list[dict[str, object]] = []
    for ref_rgb, ref_hex, ref_weight in ref_items:
        best_de = float("inf")
        best_hex = ""
        for cand_rgb, cand_hex, _ in cand_items:
            distance = delta_e_2000(ref_rgb, cand_rgb)
            if distance < best_de:
                best_de = distance
                best_hex = cand_hex
        norm_share = ref_weight / ref_total
        recall_sum += norm_share * best_de
        if best_de > max_ref_de:
            max_ref_de = best_de
        gaps.append(
            {
                "ref_hex": ref_hex,
                "ref_share": round(norm_share, 4),
                "nearest_cand_hex": best_hex,
                "delta_e": round(best_de, 2),
            }
        )

    precision_sum = 0.0
    for cand_rgb, _, cand_weight in cand_items:
        best_de = min(delta_e_2000(cand_rgb, ref_rgb) for ref_rgb, _, _ in ref_items)
        precision_sum += (cand_weight / cand_total) * best_de

    gaps.sort(key=lambda item: float(item["delta_e"]) * (0.5 + float(item["ref_share"])), reverse=True)
    symmetric = 0.65 * recall_sum + 0.35 * precision_sum
    return {
        "recall_de2000": round(recall_sum, 3),
        "precision_de2000": round(precision_sum, 3),
        "symmetric_de2000": round(symmetric, 3),
        "max_ref_de2000": round(max_ref_de, 3),
        "worst_gaps": gaps[:5],
    }


def _classify_easing_family(easing_text: str) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    lowered = str(easing_text or "").strip().lower()
    if not lowered or lowered == "linear":
        return "linear"
    if "spring" in lowered:
        return "spring"
    bezier_match = re.search(
        r"cubic-bezier\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)",
        lowered,
    )
    if bezier_match:
        y_first = float(bezier_match.group(2))
        y_second = float(bezier_match.group(4))
        if y_first > 1.02 or y_second > 1.02 or y_first < -0.02:
            return "spring"
        if y_first >= 0.4 and y_second >= 0.9:
            return "ease-out"
        if y_first < 0.25 and y_second > 0.75:
            return "ease-in-out"
        return "ease"
    if "ease-in-out" in lowered:
        return "ease-in-out"
    if "ease-out" in lowered:
        return "ease-out"
    if "ease-in" in lowered:
        return "ease-in"
    return "ease"


def _parse_transition_durations_ms(motion_node: dict[str, object]) -> list[float]:
    durations: list[float] = []
    raw_transitions = motion_node.get("transitions", [])
    if isinstance(raw_transitions, list):
        for entry in raw_transitions:
            if isinstance(entry, dict) and entry.get("duration_ms") is not None:
                value = float(entry["duration_ms"])
                if value > 0.0:
                    durations.append(value)
            elif isinstance(entry, str):
                for matched in _DURATION_RE.finditer(entry):
                    amount = float(matched.group(1))
                    unit = matched.group(2).lower()
                    durations.append(amount * 1000.0 if unit == "s" else amount)
    return durations


def _extract_easing_families(motion_node: dict[str, object]) -> set[str]:
    families: set[str] = set()
    raw_transitions = motion_node.get("transitions", [])
    if isinstance(raw_transitions, list):
        for entry in raw_transitions:
            if isinstance(entry, dict):
                families.add(_classify_easing_family(str(entry.get("easing", ""))))
            elif isinstance(entry, str):
                families.add(_classify_easing_family(entry))
    raw_anims = motion_node.get("doc_animations", [])
    if isinstance(raw_anims, list):
        for entry in raw_anims:
            if isinstance(entry, dict) and entry.get("easing"):
                families.add(_classify_easing_family(str(entry["easing"])))
    return families


def _effect_presence_flags(blueprint: dict[str, object]) -> dict[str, bool]:
    effects = blueprint.get("css_effects", {})
    if not isinstance(effects, dict):
        effects = {}
    masks = list(effects.get("masks", [])) if isinstance(effects.get("masks"), list) else []
    clips = list(effects.get("clip_paths", [])) if isinstance(effects.get("clip_paths"), list) else []
    meaningful_clips = [clip for clip in clips if "inset(50%)" not in str(clip).replace(" ", "")]
    return {
        "gradients": bool(effects.get("gradients")),
        "backdrop_filters": bool(effects.get("backdrop_filters")),
        "box_shadows": bool(effects.get("box_shadows")),
        "masks_or_clips": bool(masks or meaningful_clips),
        "blend_modes": bool(effects.get("blend_modes")),
        "css_filters": bool(effects.get("filter_effects")),
        "svg_visuals": int(effects.get("svg_gradients", 0)) > 0 or int(effects.get("svg_filters", 0)) > 0,
    }


def compute_effect_motion_parity(
    reference_blueprint: dict[str, object],
    candidate_blueprint: dict[str, object],
) -> dict[str, object]:
    """Score reference-conditioned CSS effects, hover state diffs, and motion parity in [0, 1]."""
    ref_flags = _effect_presence_flags(reference_blueprint)
    cand_flags = _effect_presence_flags(candidate_blueprint)
    missing_effects: list[str] = []

    active_ref_primitives = [name for name, present in ref_flags.items() if present]
    if not active_ref_primitives:
        effects_score = 1.0
    else:
        matched_count = 0
        for name in active_ref_primitives:
            if cand_flags[name]:
                matched_count += 1
            else:
                missing_effects.append(f"Missing CSS/SVG effect present on reference: {name}")
        effects_score = matched_count / len(active_ref_primitives)

    # Light restraint penalty if candidate invents unrequested glass/gradient on a flat reference.
    restraint_penalty = 0.0
    for restrained_key in ("backdrop_filters", "gradients"):
        if not ref_flags[restrained_key] and cand_flags[restrained_key]:
            restraint_penalty += 0.10
            missing_effects.append(f"Remove unrequested {restrained_key} (reference has none)")
    effects_score = float(np.clip(effects_score - restraint_penalty, 0.0, 1.0))

    ref_hover = reference_blueprint.get("hover_diffs", [])
    cand_hover = candidate_blueprint.get("hover_diffs", [])
    ref_has_hover = isinstance(ref_hover, list) and len(ref_hover) > 0
    cand_has_hover = isinstance(cand_hover, list) and len(cand_hover) > 0
    if not ref_has_hover:
        hover_score = 1.0
    elif cand_has_hover:
        hover_score = 1.0
    else:
        hover_score = 0.0
        missing_effects.append("Missing :hover state color/background/border transition on links or buttons")

    ref_motion = reference_blueprint.get("motion", {})
    cand_motion = candidate_blueprint.get("motion", {})
    if not isinstance(ref_motion, dict):
        ref_motion = {}
    if not isinstance(cand_motion, dict):
        cand_motion = {}

    ref_durations = _parse_transition_durations_ms(ref_motion)
    cand_durations = _parse_transition_durations_ms(cand_motion)
    if not ref_durations and not cand_durations:
        duration_score = 1.0
    elif not ref_durations:
        duration_score = 0.85
    elif not cand_durations:
        duration_score = 0.0
        missing_effects.append(f"Missing CSS transitions (reference uses ~{int(ref_durations[0])}ms)")
    else:
        matches = []
        for target_ms in ref_durations[:6]:
            nearest_diff = min(abs(target_ms - cand_ms) for cand_ms in cand_durations)
            tolerance = max(40.0, target_ms * 0.25)
            matches.append(max(0.0, 1.0 - nearest_diff / (tolerance * 4.0)))
        duration_score = float(sum(matches) / len(matches))

    ref_easings = _extract_easing_families(ref_motion)
    cand_easings = _extract_easing_families(cand_motion)
    if not ref_easings:
        easing_score = 1.0
    elif not cand_easings:
        easing_score = 0.0
    else:
        overlap = len(ref_easings & cand_easings)
        easing_score = overlap / len(ref_easings)

    ref_kf = ref_motion.get("keyframes_names", [])
    cand_kf = cand_motion.get("keyframes_names", [])
    ref_has_kf = isinstance(ref_kf, list) and len(ref_kf) > 0
    cand_has_kf = isinstance(cand_kf, list) and len(cand_kf) > 0
    if not ref_has_kf:
        kf_score = 1.0
    elif cand_has_kf:
        kf_score = 1.0
    else:
        kf_score = 0.0
        missing_effects.append("Missing @keyframes motion rule present on reference")

    motion_score = 0.45 * duration_score + 0.30 * easing_score + 0.25 * kf_score
    overall_parity = 0.45 * effects_score + 0.25 * hover_score + 0.30 * motion_score

    return {
        "overall_parity": round(float(overall_parity), 4),
        "effects_parity": round(float(effects_score), 4),
        "hover_parity": round(float(hover_score), 4),
        "motion_parity": round(float(motion_score), 4),
        "ref_flags": ref_flags,
        "cand_flags": cand_flags,
        "missing_effects": missing_effects,
    }
