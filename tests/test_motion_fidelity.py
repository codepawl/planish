"""Tests for temporal frame motion metrics, flicker/hover checks, and WebGL/3D parity."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from planish.cli import main as cli_main
from planish.motion_fidelity import (
    compute_shader_technique_parity,
    compute_temporal_motion_metrics,
)


def _save_solid_with_rect(path: Path, bg_color: tuple[int, int, int], rect_x: int) -> None:
    image = Image.new("RGB", (480, 300), bg_color)
    draw = ImageDraw.Draw(image)
    draw.rectangle([rect_x, 60, rect_x + 120, 180], fill=(83, 58, 253))
    image.save(path)


def test_temporal_motion_alive_frozen_and_flicker(tmp_path: Path) -> None:
    moving_paths = [tmp_path / f"move_{index}.png" for index in range(3)]
    _save_solid_with_rect(moving_paths[0], (255, 255, 255), 40)
    _save_solid_with_rect(moving_paths[1], (255, 255, 255), 110)
    _save_solid_with_rect(moving_paths[2], (255, 255, 255), 180)
    hover_before = tmp_path / "hb.png"
    hover_after = tmp_path / "ha.png"
    _save_solid_with_rect(hover_before, (255, 255, 255), 40)
    _save_solid_with_rect(hover_after, (255, 255, 255), 44)

    alive = compute_temporal_motion_metrics(
        moving_paths,
        hover_pair=(hover_before, hover_after),
        canvas_bbox={"x": 0, "y": 0, "w": 1440, "h": 900},
    )
    assert alive["canvas_is_alive"] is True
    assert alive["flicker_detected"] is False
    assert alive["hover_is_visible"] is True
    assert float(alive["temporal_health_score"]) >= 0.9

    frozen_paths = [moving_paths[0], moving_paths[0], moving_paths[0]]
    frozen = compute_temporal_motion_metrics(
        frozen_paths,
        hover_pair=(hover_before, hover_before),
        canvas_bbox={"x": 0, "y": 0, "w": 1440, "h": 900},
    )
    assert frozen["canvas_is_alive"] is False
    assert frozen["hover_is_visible"] is False
    assert float(frozen["temporal_health_score"]) < 0.7

    flicker_a = tmp_path / "flicker_a.png"
    flicker_b = tmp_path / "flicker_b.png"
    Image.new("RGB", (480, 300), (10, 10, 10)).save(flicker_a)
    Image.new("RGB", (480, 300), (245, 245, 245)).save(flicker_b)
    flicker = compute_temporal_motion_metrics([flicker_a, flicker_b, flicker_a])
    assert flicker["flicker_detected"] is True
    assert flicker["canvas_is_alive"] is False


def test_shader_technique_parity_variants() -> None:
    ref_webgl = {
        "pipeline": "webgl2",
        "shader_count": 2,
        "primitives": ["simplex_or_perlin_noise", "vertex_wave_displacement", "dFdy_derivative_highlight"],
        "uniform_families": ["time_driven", "resolution_aware"],
    }
    good_cand = {
        "pipeline": "webgl2",
        "shader_count": 2,
        "shader_compile_errors": [],
        "primitives": ["simplex_or_perlin_noise", "vertex_wave_displacement", "dFdy_derivative_highlight"],
        "uniform_families": ["time_driven", "resolution_aware"],
    }
    parity_good = compute_shader_technique_parity(ref_webgl, good_cand, candidate_canvas_alive=True, runtime_error_count=0)
    assert parity_good["required"] is True
    assert float(parity_good["overall_parity"]) == 1.0
    assert list(parity_good["missing_capabilities"]) == []

    broken_cand = {
        "pipeline": "webgl2",
        "shader_count": 2,
        "shader_compile_errors": ["ERROR: 0:12: undeclared identifier"],
        "primitives": [],
        "uniform_families": [],
    }
    parity_broken = compute_shader_technique_parity(ref_webgl, broken_cand, candidate_canvas_alive=False, runtime_error_count=1)
    assert float(parity_broken["overall_parity"]) < 0.2
    assert len(list(parity_broken["missing_capabilities"])) >= 3

    non_webgl_ref = {"pipeline": "none", "shader_count": 0, "primitives": [], "uniform_families": []}
    parity_skip = compute_shader_technique_parity(non_webgl_ref, {"shader_count": 0}, candidate_canvas_alive=False)
    assert parity_skip["required"] is False
    assert float(parity_skip["overall_parity"]) == 1.0


def test_cli_audit_motion_round_trip(tmp_path: Path, capsys) -> None:
    frame_0 = tmp_path / "f0.png"
    frame_1 = tmp_path / "f1.png"
    _save_solid_with_rect(frame_0, (250, 250, 250), 20)
    _save_solid_with_rect(frame_1, (250, 250, 250), 120)

    ref_bp = tmp_path / "ref_bp.json"
    cand_bp = tmp_path / "cand_bp.json"
    ref_bp.write_text(
        json.dumps(
            {
                "webgl_summary": {
                    "pipeline": "webgl2",
                    "shader_count": 2,
                    "primitives": ["simplex_or_perlin_noise"],
                    "uniform_families": ["time_driven"],
                }
            }
        ),
        encoding="utf-8",
    )
    cand_bp.write_text(
        json.dumps(
            {
                "webgl_summary": {
                    "pipeline": "webgl2",
                    "shader_count": 2,
                    "shader_compile_errors": [],
                    "primitives": ["simplex_or_perlin_noise"],
                    "uniform_families": ["time_driven"],
                },
                "runtime_errors": [],
                "motion_frames": {"primary_canvas_bbox": {"x": 0, "y": 0, "w": 1440, "h": 900}},
            }
        ),
        encoding="utf-8",
    )

    exit_code = cli_main(
        [
            "audit-motion",
            "--frames",
            str(frame_0),
            str(frame_1),
            "--ref-bp",
            str(ref_bp),
            "--cand-bp",
            str(cand_bp),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["temporal_motion"]["canvas_is_alive"] is True
    assert float(payload["shader_technique_parity"]["overall_parity"]) == 1.0
