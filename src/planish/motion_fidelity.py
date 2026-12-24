"""Pure-Python temporal frame motion verifier and clean-room WebGL/3D parity scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SHADER_PRIMITIVE_LABELS = {
    "simplex_or_perlin_noise": "procedural simplex/perlin noise",
    "fbm_octaves": "multi-octave FBM noise",
    "domain_warping": "domain warping",
    "vertex_wave_displacement": "vertex wave displacement",
    "dFdy_derivative_highlight": "derivative (dFdy/dFdx) fold highlight",
    "fresnel_or_rim_lighting": "Fresnel or rim lighting",
    "3d_projection_matrix": "3D perspective/model-view projection",
    "pbr_or_phong_lighting": "surface normal Phong/PBR lighting",
    "palette_ramp_texture": "palette ramp color mapping",
    "grain_or_dither": "film grain or dithering",
    "sdf_raymarching": "SDF raymarching",
}

UNIFORM_FAMILY_LABELS = {
    "time_driven": "time uniform (u_time)",
    "resolution_aware": "resolution uniform (u_resolution)",
    "mouse_interactive": "pointer/mouse uniform",
    "wave_or_twist_params": "wave/displacement parameters",
    "lighting_or_grading_params": "lighting/contrast/grading parameters",
}


def _load_rgb_array(image_path: Path, size: tuple[int, int] = (480, 300)) -> np.ndarray:
    with Image.open(image_path) as opened_image:
        resized = opened_image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _crop_normalized_bbox(
    image_array: np.ndarray,
    canvas_bbox: dict[str, float] | None,
    viewport: tuple[int, int],
) -> np.ndarray | None:
    if not canvas_bbox:
        return None
    view_w = max(1.0, float(viewport[0]))
    view_h = max(1.0, float(viewport[1]))
    box_w = float(canvas_bbox.get("w", 0.0))
    box_h = float(canvas_bbox.get("h", 0.0))
    if box_w <= 20.0 or box_h <= 20.0:
        return None
    height, width, _ = image_array.shape
    left = int(max(0, min(width - 1, round((float(canvas_bbox.get("x", 0.0)) / view_w) * width))))
    top = int(max(0, min(height - 1, round((float(canvas_bbox.get("y", 0.0)) / view_h) * height))))
    right = int(max(left + 1, min(width, round(((float(canvas_bbox.get("x", 0.0)) + box_w) / view_w) * width))))
    bottom = int(max(top + 1, min(height, round(((float(canvas_bbox.get("y", 0.0)) + box_h) / view_h) * height))))
    if right - left < 8 or bottom - top < 8:
        return None
    return image_array[top:bottom, left:right, :]


def compute_temporal_motion_metrics(
    frame_paths: list[Path],
    *,
    hover_pair: tuple[Path, Path] | None = None,
    canvas_bbox: dict[str, float] | None = None,
    viewport: tuple[int, int] = (1440, 900),
) -> dict[str, object]:
    """Measure real rendered frame liveness, flicker, optional canvas crop motion, and hover delta."""
    existing_paths = [Path(item) for item in frame_paths if Path(item).is_file()]
    if not existing_paths:
        return {
            "frame_count": 0,
            "blank_frame_count": 0,
            "step_deltas": [],
            "ambient_motion_delta": 0.0,
            "active_pixel_ratio": 0.0,
            "flicker_detected": False,
            "canvas_motion_delta": None,
            "canvas_active_ratio": None,
            "canvas_is_alive": False,
            "hover_pixel_delta": None,
            "hover_changed_ratio": None,
            "hover_is_visible": None,
            "temporal_health_score": 0.0,
        }

    frames = [_load_rgb_array(frame_path) for frame_path in existing_paths]
    blank_count = sum(1 for frame in frames if float(np.std(frame) * 255.0) < 3.0)

    step_deltas: list[float] = []
    active_ratios: list[float] = []
    threshold = 6.0 / 255.0
    for index in range(len(frames) - 1):
        diff = np.abs(frames[index + 1] - frames[index])
        per_pixel_max = np.max(diff, axis=2)
        step_deltas.append(float(np.mean(diff)))
        active_ratios.append(float(np.mean(per_pixel_max > threshold)))

    ambient_delta = float(np.mean(step_deltas)) if step_deltas else 0.0
    active_ratio = float(np.mean(active_ratios)) if active_ratios else 0.0
    flicker_detected = bool(step_deltas and max(step_deltas) > 0.35)

    canvas_delta: float | None = None
    canvas_active: float | None = None
    if canvas_bbox is not None and len(frames) >= 2:
        cropped_frames = [_crop_normalized_bbox(frame, canvas_bbox, viewport) for frame in frames]
        valid_crops = [crop for crop in cropped_frames if crop is not None]
        if len(valid_crops) >= 2:
            crop_deltas: list[float] = []
            crop_ratios: list[float] = []
            for index in range(len(valid_crops) - 1):
                diff = np.abs(valid_crops[index + 1] - valid_crops[index])
                crop_deltas.append(float(np.mean(diff)))
                crop_ratios.append(float(np.mean(np.max(diff, axis=2) > threshold)))
            canvas_delta = float(np.mean(crop_deltas))
            canvas_active = float(np.mean(crop_ratios))

    if canvas_delta is not None and canvas_active is not None:
        canvas_is_alive = bool(canvas_delta >= 0.0015 and canvas_active >= 0.01 and not flicker_detected)
    else:
        canvas_is_alive = bool(ambient_delta >= 0.0015 and active_ratio >= 0.005 and not flicker_detected)

    hover_delta: float | None = None
    hover_changed_ratio: float | None = None
    hover_visible: bool | None = None
    if hover_pair is not None and Path(hover_pair[0]).is_file() and Path(hover_pair[1]).is_file():
        before_arr = _load_rgb_array(Path(hover_pair[0]))
        after_arr = _load_rgb_array(Path(hover_pair[1]))
        diff = np.abs(after_arr - before_arr)
        hover_delta = float(np.mean(diff))
        hover_changed_ratio = float(np.mean(np.max(diff, axis=2) > threshold))
        hover_visible = bool(hover_changed_ratio >= 0.0008 or hover_delta >= 0.0004)

    if blank_count > 0:
        health_score = 0.0
    else:
        health_score = 1.0
        if flicker_detected:
            health_score -= 0.60
        if canvas_bbox is not None and not canvas_is_alive:
            health_score -= 0.45
        health_score = float(max(0.0, min(1.0, health_score)))

    return {
        "frame_count": len(frames),
        "blank_frame_count": blank_count,
        "step_deltas": [round(value, 5) for value in step_deltas],
        "ambient_motion_delta": round(ambient_delta, 5),
        "active_pixel_ratio": round(active_ratio, 5),
        "flicker_detected": flicker_detected,
        "canvas_motion_delta": round(canvas_delta, 5) if canvas_delta is not None else None,
        "canvas_active_ratio": round(canvas_active, 5) if canvas_active is not None else None,
        "canvas_is_alive": canvas_is_alive,
        "hover_pixel_delta": round(hover_delta, 5) if hover_delta is not None else None,
        "hover_changed_ratio": round(hover_changed_ratio, 5) if hover_changed_ratio is not None else None,
        "hover_is_visible": hover_visible,
        "temporal_health_score": round(health_score, 4),
    }


def compute_shader_technique_parity(
    reference_webgl: dict[str, object],
    candidate_webgl: dict[str, object],
    *,
    candidate_canvas_alive: bool = True,
    runtime_error_count: int = 0,
) -> dict[str, object]:
    """Score clean-room WebGL/WebGPU technique parity without copying proprietary GLSL."""
    ref_shader_count = int(reference_webgl.get("shader_count", 0) or 0)
    cand_shader_count = int(candidate_webgl.get("shader_count", 0) or 0)
    cand_compile_errors = list(candidate_webgl.get("shader_compile_errors", []) or [])
    total_errors = len(cand_compile_errors) + max(0, int(runtime_error_count))

    if ref_shader_count == 0:
        score = 1.0 if total_errors == 0 else max(0.0, 1.0 - 0.35 * total_errors)
        missing = [f"Fix {total_errors} WebGL/runtime error(s)"] if total_errors > 0 else []
        return {
            "required": False,
            "overall_parity": round(score, 4),
            "pipeline_active": 1.0 if total_errors == 0 else 0.0,
            "canvas_alive": 1.0 if candidate_canvas_alive else 0.0,
            "primitive_overlap": 1.0,
            "uniform_overlap": 1.0,
            "ref_primitives": [],
            "cand_primitives": list(candidate_webgl.get("primitives", []) or []),
            "missing_capabilities": missing,
        }

    missing_capabilities: list[str] = []
    if cand_shader_count >= 1 and total_errors == 0:
        pipeline_active = 1.0
    elif cand_shader_count >= 1:
        pipeline_active = 0.25
        missing_capabilities.append(
            f"Fix shader/runtime errors ({len(cand_compile_errors)} compile, {runtime_error_count} runtime)."
        )
    else:
        pipeline_active = 0.0
        missing_capabilities.append("Implement an original clean-room inline WebGL2 shader canvas (no external JS CDNs).")

    alive_score = 1.0 if candidate_canvas_alive else 0.0
    if not candidate_canvas_alive:
        missing_capabilities.append("Animate shader uniforms across requestAnimationFrame so the canvas moves over time.")

    ref_primitives = {str(item) for item in (reference_webgl.get("primitives", []) or [])}
    cand_primitives = {str(item) for item in (candidate_webgl.get("primitives", []) or [])}
    if not ref_primitives:
        primitive_overlap = 1.0
    else:
        matched_primitives = ref_primitives & cand_primitives
        primitive_overlap = len(matched_primitives) / len(ref_primitives)
        for missing_name in sorted(ref_primitives - cand_primitives):
            label = SHADER_PRIMITIVE_LABELS.get(missing_name, missing_name)
            missing_capabilities.append(f"Add clean-room shader technique: {label}.")

    ref_uniforms = {str(item) for item in (reference_webgl.get("uniform_families", []) or [])}
    cand_uniforms = {str(item) for item in (candidate_webgl.get("uniform_families", []) or [])}
    if not ref_uniforms:
        uniform_overlap = 1.0
    else:
        matched_uniforms = ref_uniforms & cand_uniforms
        uniform_overlap = len(matched_uniforms) / len(ref_uniforms)
        for missing_name in sorted(ref_uniforms - cand_uniforms):
            label = UNIFORM_FAMILY_LABELS.get(missing_name, missing_name)
            missing_capabilities.append(f"Wire clean-room uniform family: {label}.")

    overall = (
        0.30 * pipeline_active
        + 0.30 * alive_score
        + 0.25 * primitive_overlap
        + 0.15 * uniform_overlap
    )
    return {
        "required": True,
        "overall_parity": round(float(overall), 4),
        "pipeline_active": round(float(pipeline_active), 4),
        "canvas_alive": round(float(alive_score), 4),
        "primitive_overlap": round(float(primitive_overlap), 4),
        "uniform_overlap": round(float(uniform_overlap), 4),
        "ref_primitives": sorted(ref_primitives),
        "cand_primitives": sorted(cand_primitives),
        "missing_capabilities": missing_capabilities,
    }
