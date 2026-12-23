"""Tests for wide-gamut CSS color parsing, CIEDE2000, and effect/motion parity."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from planish.color_fidelity import (
    compute_effect_motion_parity,
    compute_palette_delta_e,
    delta_e_2000,
    extract_dominant_palette_from_png,
    lab_delta_e_2000,
    parse_css_color_to_srgb,
    srgb_to_hex,
    srgb_to_oklch,
)


def test_parse_css_colors_including_wide_gamut() -> None:
    assert parse_css_color_to_srgb("#fff") == (255, 255, 255, 1.0)
    assert parse_css_color_to_srgb("#0d1738") == (13, 23, 56, 1.0)
    assert parse_css_color_to_srgb("rgb(255, 255, 2)") == (255, 255, 2, 1.0)
    assert parse_css_color_to_srgb("rgba(83, 58, 253, 0.5)") == (83, 58, 253, 0.5)

    oklab_dark = parse_css_color_to_srgb("oklab(0.149576 0.0000068 0.0000029 / 0.76)")
    assert oklab_dark is not None
    assert oklab_dark[0] < 20 and oklab_dark[1] < 20 and oklab_dark[2] < 20
    assert abs(oklab_dark[3] - 0.76) < 0.01

    oklch_white = parse_css_color_to_srgb("oklch(100% 0 0)")
    assert oklch_white == (255, 255, 255, 1.0)

    lch_hairline = parse_css_color_to_srgb("lch(100 0 0 / 0.137)")
    assert lch_hairline is not None
    assert lch_hairline[:3] == (255, 255, 255)
    assert abs(lch_hairline[3] - 0.137) < 0.01

    p3_orange = parse_css_color_to_srgb("color(display-p3 0.99 0.4 0.02)")
    assert p3_orange is not None
    assert p3_orange[0] >= 250
    assert 60 <= p3_orange[1] <= 125
    assert p3_orange[2] <= 25

    assert parse_css_color_to_srgb("not-a-color") is None
    assert srgb_to_hex((13, 23, 56)) == "#0d1738"
    assert srgb_to_oklch((255, 255, 255)).startswith("oklch(100.0%")


def test_ciede2000_reference_values() -> None:
    # Sharma, Wu, Dalal (2005) Table 1 pair #1: exact reference is 2.0425.
    distance_ref = lab_delta_e_2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485))
    assert abs(distance_ref - 2.0425) < 0.002
    assert delta_e_2000((13, 23, 56), (13, 23, 56)) == 0.0
    assert delta_e_2000((0, 0, 0), (255, 255, 255)) > 99.0


def test_palette_delta_e_detects_missing_accent_block(tmp_path: Path) -> None:
    ref_img = Image.new("RGB", (320, 200), (237, 237, 237))
    for coord_x in range(40, 180):
        for coord_y in range(40, 140):
            ref_img.putpixel((coord_x, coord_y), (255, 255, 2))
    ref_path = tmp_path / "ref.png"
    ref_img.save(ref_path)

    cand_missing_img = Image.new("RGB", (320, 200), (237, 237, 237))
    cand_missing_path = tmp_path / "cand_missing.png"
    cand_missing_img.save(cand_missing_path)

    ref_swatches = extract_dominant_palette_from_png(ref_path, max_colors=4)
    cand_missing_swatches = extract_dominant_palette_from_png(cand_missing_path, max_colors=4)

    exact_match = compute_palette_delta_e(ref_swatches, ref_swatches)
    assert float(exact_match["symmetric_de2000"]) < 0.01

    missing_score = compute_palette_delta_e(ref_swatches, cand_missing_swatches)
    assert float(missing_score["recall_de2000"]) > 5.0
    assert float(missing_score["max_ref_de2000"]) > 25.0
    assert len(list(missing_score["worst_gaps"])) >= 1


def test_effect_motion_parity_rich_and_minimal() -> None:
    linear_ref = {
        "css_effects": {
            "gradients": ["linear-gradient(rgba(11,11,11,0.8), oklab(0.15 0 0))"],
            "backdrop_filters": ["blur(20px)"],
            "box_shadows": ["rgb(35, 37, 42) 0px 0px 0px 1px inset"],
            "masks": [],
            "clip_paths": [],
            "blend_modes": [],
            "filter_effects": [],
            "svg_gradients": 12,
            "svg_filters": 1,
        },
        "hover_diffs": [{"tag": "a", "diffs": {"color": {"from": "gray", "to": "white"}}}],
        "motion": {
            "transitions": [{"property": "color", "duration_ms": 150, "easing": "cubic-bezier(0.25, 0.46, 0.45, 0.94)"}],
            "keyframes_names": ["fadeIn"],
        },
    }
    bare_candidate = {
        "css_effects": {},
        "hover_diffs": [],
        "motion": {"transitions": [], "keyframes_names": []},
    }
    low_parity = compute_effect_motion_parity(linear_ref, bare_candidate)
    assert float(low_parity["overall_parity"]) < 0.1
    assert len(list(low_parity["missing_effects"])) >= 4

    matching_candidate = {
        "css_effects": {
            "gradients": ["radial-gradient(circle, rgba(255,255,255,0.06), transparent)"],
            "backdrop_filters": ["blur(16px)"],
            "box_shadows": ["0 0 0 1px rgba(255,255,255,0.1)"],
            "svg_gradients": 2,
        },
        "hover_diffs": [{"tag": "button", "diffs": {"background-color": {"from": "a", "to": "b"}}}],
        "motion": {
            "transitions": [{"property": "color", "duration_ms": 160, "easing": "ease-out"}],
            "keyframes_names": ["rise"],
        },
    }
    high_parity = compute_effect_motion_parity(linear_ref, matching_candidate)
    assert float(high_parity["overall_parity"]) > 0.85

    flat_ref = {"css_effects": {}, "hover_diffs": [], "motion": {"transitions": [], "keyframes_names": []}}
    bloated_cand = {
        "css_effects": {"backdrop_filters": ["blur(12px)"], "gradients": ["linear-gradient(red, blue)"]},
        "hover_diffs": [],
        "motion": {"transitions": [], "keyframes_names": []},
    }
    flat_check = compute_effect_motion_parity(flat_ref, bloated_cand)
    assert float(flat_check["effects_parity"]) == 0.8
