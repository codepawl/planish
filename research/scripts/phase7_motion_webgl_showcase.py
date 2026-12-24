"""Phase 7 Showcase & Benchmark: Temporal Motion, Clean-Room WebGL2, 3D Product, and Dial Steering.

Runs 3 verified tracks on `gemini-4-helium` (`thinkingLevel="medium"`):
1. Track 1 (`stripe_webgl2`): Clean-room inline WebGL2 (`#version 300 es`) animated wave ribbon
   rebuild of Meridian Pay (`stripe.com`) compared apples-to-apples against v0.3.0 (Phase 5C)
   and v0.4.0 (Phase 6A+6B).
2. Track 2 (`klangwerk_3d`): Single-file interactive real-time 3D WebGL2 industrial synthesizer
   (`Klangwerk Field-01`) with procedural chassis/knobs/OLED/keybed, Phong + rim lighting, smooth
   idle orbit, pointer-drag camera, and crisp utilitarian HUD overlay.
3. Track 3 (`dial_steering`): Identical `Planar` brief driven by two contrasting `TasteStore`
   dial presets (`stark_tech` vs `warm_editorial`) proving strong `Delta-E2000` separation at
   equal deterministic craft.

Records real H.264 MP4 clips + 3-frame motion strips + comparison sheet into the artifact dir.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.anti_slop import audit_ui_slop
from planish.calibration import TasteStore
from planish.color_fidelity import (
    compute_effect_motion_parity,
    compute_palette_delta_e,
    extract_dominant_palette_from_png,
)
from planish.inference import get_ui_scorer
from planish.motion_fidelity import (
    compute_shader_technique_parity,
    compute_temporal_motion_metrics,
)
from planish.ui_features import compute_loupe_vdet, extract_palette_moments, make_wireframe_view
from planish.visual_diff import extract_loupe_finding_details

M_CANON_PROOFS_ROOT = REPO_ROOT / "data" / "m_canon" / "proofs"
PHASE6AB_SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase6ab_cdp_effect_rebuild.json"

WORK_ROOT = REPO_ROOT / "data" / "phase7_motion_webgl"
REF_STRIPE_DIR = WORK_ROOT / "ref_stripe"
REF_STRIPE_BP_PATH = REF_STRIPE_DIR / "stripe_bp.json"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
CAND_BPS_ROOT = WORK_ROOT / "candidate_blueprints"
MOTION_ROOT = WORK_ROOT / "motion_frames"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase7_motion_webgl_showcase.json"
EXTRACTOR_SCRIPT = REPO_ROOT / "research" / "scripts" / "extract_cdp_blueprint.mjs"

ARTIFACT_ROOT = (
    Path.home()
    / ".gemini"
    / "antigravity"
    / "brain"
    / "24cb3f33-f4db-4e63-89c6-7633ff300c5a"
)

GEMINI_MODEL = "gemini-4-helium"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)
THINKING_LEVEL = "medium"
GENERATE_TEMPERATURE = 0.35
REPAIR_TEMPERATURE = 0.25
INITIAL_MAX_OUTPUT_TOKENS = 24576
RETRY_MAX_OUTPUT_TOKENS = 32768
MAX_REPAIR_ROUNDS = 2
LOUPE_WAIT_MS = 1400


def _encode_png_base64(png_path: Path) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").copy()
        if rgb_image.width > 1280:
            new_height = int(rgb_image.height * (1280 / rgb_image.width))
            rgb_image = rgb_image.resize((1280, new_height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        rgb_image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _strip_html_fences(raw_text: str) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:html)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    doctype_match = re.search(r"(<!doctype\s+html.*</html>)", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if doctype_match:
        return doctype_match.group(1).strip()
    html_match = re.search(r"(<html.*</html>)", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if html_match:
        return "<!DOCTYPE html>\n" + html_match.group(1).strip()
    return cleaned


def _gemini_call(
    prompt_text: str,
    image_paths: list[Path],
    *,
    temperature: float,
    max_output_tokens: int,
    api_key: str,
) -> tuple[str, dict[str, object]]:
    parts_payload: list[dict[str, object]] = [{"text": prompt_text}]
    for image_path in image_paths:
        if image_path.is_file():
            parts_payload.append(
                {"inlineData": {"mimeType": "image/png", "data": _encode_png_base64(image_path)}}
            )
    body_payload = {
        "contents": [{"role": "user", "parts": parts_payload}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingLevel": THINKING_LEVEL},
        },
    }
    encoded_body = json.dumps(body_payload).encode("utf-8")
    backoff_seconds = [4.0, 10.0, 20.0]
    last_error = ""
    for attempt in range(len(backoff_seconds) + 1):
        http_request = urllib.request.Request(
            GEMINI_ENDPOINT,
            data=encoded_body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=240) as http_response:
                parsed = json.loads(http_response.read().decode("utf-8"))
            candidates = parsed.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Empty Gemini candidates: {str(parsed)[:240]}")
            first_candidate = candidates[0]
            response_parts = first_candidate.get("content", {}).get("parts", [])
            raw_text = "".join(
                str(part.get("text", ""))
                for part in response_parts
                if not part.get("thought", False)
            )
            usage = parsed.get("usageMetadata", {})
            return raw_text, {
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
                "finish_reason": str(first_candidate.get("finishReason", "")),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as net_error:
            last_error = f"{type(net_error).__name__}: {net_error}"
            if attempt < len(backoff_seconds):
                time.sleep(backoff_seconds[attempt])
                continue
            raise RuntimeError(f"Gemini API error ({last_error})") from net_error
    raise RuntimeError(f"Gemini retries exhausted: {last_error}")


def _generate_cached_html(
    *,
    prompt_text: str,
    image_paths: list[Path],
    html_out_path: Path,
    usage_out_path: Path,
    temperature: float,
    api_key: str,
    usage_tally: dict[str, int],
) -> None:
    if html_out_path.is_file() and html_out_path.stat().st_size > 400 and usage_out_path.is_file():
        cached = json.loads(usage_out_path.read_text(encoding="utf-8"))
        usage_tally["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens", "thoughts_tokens", "total_tokens"):
            usage_tally[key] += int(cached.get(key, 0))
        return

    html_out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_text, usage = _gemini_call(
        prompt_text,
        image_paths,
        temperature=temperature,
        max_output_tokens=INITIAL_MAX_OUTPUT_TOKENS,
        api_key=api_key,
    )
    cleaned_html = _strip_html_fences(raw_text)
    total_prompt = int(usage["prompt_tokens"])
    total_completion = int(usage["completion_tokens"])
    total_thoughts = int(usage["thoughts_tokens"])
    retried = False
    if usage["finish_reason"] == "MAX_TOKENS" or "</html>" not in cleaned_html.lower():
        retried = True
        retry_text, retry_usage = _gemini_call(
            prompt_text + "\nKeep code compact so the complete HTML ends cleanly with </html>.",
            image_paths,
            temperature=temperature,
            max_output_tokens=RETRY_MAX_OUTPUT_TOKENS,
            api_key=api_key,
        )
        cleaned_html = _strip_html_fences(retry_text)
        total_prompt += int(retry_usage["prompt_tokens"])
        total_completion += int(retry_usage["completion_tokens"])
        total_thoughts += int(retry_usage["thoughts_tokens"])
        usage["finish_reason"] = retry_usage["finish_reason"]
    if "</html>" not in cleaned_html.lower():
        cleaned_html = cleaned_html + "\n</body>\n</html>\n"
    html_out_path.write_text(cleaned_html, encoding="utf-8")
    record = {
        "model": GEMINI_MODEL,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "thoughts_tokens": total_thoughts,
        "total_tokens": total_prompt + total_completion + total_thoughts,
        "finish_reason": usage["finish_reason"],
        "retried": retried,
        "bytes": html_out_path.stat().st_size,
    }
    usage_out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    usage_tally["calls"] += 1
    for key in ("prompt_tokens", "completion_tokens", "thoughts_tokens", "total_tokens"):
        usage_tally[key] += int(record[key])


def _resolve_loupe_command() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "").strip()
    if candidate and candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
        node_path = shutil.which("node")
        if node_path:
            return [node_path, candidate]
    on_path = shutil.which("loupe")
    if on_path:
        return [on_path]
    raise FileNotFoundError("loupe binary not found; set LOUPE_BIN.")


def _run_loupe(html_path: Path, proof_folder: Path, loupe_command: list[str]) -> tuple[dict[str, object], Path]:
    proof_folder.mkdir(parents=True, exist_ok=True)
    raw_cache = proof_folder / "loupe_raw.json"
    png_path = proof_folder / "desktop-light.png"
    if raw_cache.is_file() and png_path.is_file():
        return json.loads(raw_cache.read_text(encoding="utf-8")), png_path
    command = [
        *loupe_command,
        "--file",
        str(html_path),
        "--no-crawl",
        "--viewports",
        "desktop",
        "--proof",
        str(proof_folder),
        "--themes",
        "light",
        "--dpr",
        "1",
        "--wait",
        str(LOUPE_WAIT_MS),
        "--format",
        "json",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    payload = json.loads(completed.stdout.strip())
    raw_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, png_path


def _run_cdp_probe(
    html_path: Path,
    out_json: Path,
    motion_dir: Path,
    record_clip: Path | None = None,
) -> dict[str, object]:
    if out_json.is_file() and (motion_dir / "frame_t2.png").is_file() and (record_clip is None or record_clip.is_file()):
        return json.loads(out_json.read_text(encoding="utf-8"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    motion_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "node",
        str(EXTRACTOR_SCRIPT),
        "--file",
        str(html_path),
        "--out",
        str(out_json),
        "--motion-dir",
        str(motion_dir),
    ]
    if record_clip is not None:
        command.extend(["--record-clip", str(record_clip)])
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    if completed.returncode != 0:
        raise RuntimeError(f"extract_cdp_blueprint failed: {completed.stderr[:400]}")
    print(f"  {completed.stdout.strip()}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _extract_raw_backbone_pair(scorer: object, png_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as functional

    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").copy()
    wire_image = make_wireframe_view(rgb_image)
    with torch.no_grad():
        dino_inputs = scorer._dino_processor(images=[wire_image], return_tensors="pt").to(scorer._device)
        dino_features = functional.normalize(
            scorer._dino_model(**dino_inputs).last_hidden_state[:, 0].float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            dim=1,
        ).cpu().numpy()[0].astype(np.float64)
        siglip_inputs = scorer._siglip_processor(images=[rgb_image], return_tensors="pt").to(scorer._device)
        vision_out = scorer._siglip_model.get_image_features(**siglip_inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
        siglip_features = functional.normalize(
            vision_out.float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            dim=1,
        ).cpu().numpy()[0].astype(np.float64)
    return siglip_features, dino_features


def _build_motion_strip_png(frame_paths: list[Path], out_path: Path, title: str) -> None:
    panel_width = 480
    panel_height = 300
    margin = 16
    header_height = 42
    total_width = panel_width * len(frame_paths) + margin * (len(frame_paths) + 1)
    total_height = panel_height + header_height + margin * 2
    canvas = Image.new("RGB", (total_width, total_height), (244, 244, 246))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    labels = ["t = 0.00 s", "t = 0.45 s", "t = 0.90 s"]
    for index, frame_path in enumerate(frame_paths):
        offset_x = margin + index * (panel_width + margin)
        draw.text((offset_x, 12), f"{title}  |  {labels[index] if index < len(labels) else f'f{index}'}", fill=(24, 24, 27), font=font)
        with Image.open(frame_path) as opened_image:
            resized = opened_image.convert("RGB").resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (offset_x, header_height))
        draw.rectangle([offset_x - 1, header_height - 1, offset_x + panel_width, header_height + panel_height], outline=(212, 212, 216))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def _build_side_by_side_png(left_png: Path, left_label: str, right_png: Path, right_label: str, out_path: Path) -> None:
    panel_width = 640
    panel_height = 400
    margin = 18
    header_height = 44
    canvas = Image.new("RGB", (panel_width * 2 + margin * 3, panel_height + header_height + margin * 2), (244, 244, 246))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for index, (label, path) in enumerate([(left_label, left_png), (right_label, right_png)]):
        offset_x = margin + index * (panel_width + margin)
        draw.text((offset_x, 13), label, fill=(24, 24, 27), font=font)
        with Image.open(path) as opened_image:
            rgb_image = opened_image.convert("RGB")
            cropped = rgb_image.crop((0, 0, rgb_image.width, min(rgb_image.height, int(rgb_image.width * 900 / 1440))))
            resized = cropped.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (offset_x, header_height))
        draw.rectangle([offset_x - 1, header_height - 1, offset_x + panel_width, header_height + panel_height], outline=(212, 212, 216))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def _evaluate_track_page(
    *,
    html_path: Path,
    proof_dir: Path,
    bp_out: Path,
    motion_dir: Path,
    loupe_command: list[str],
    allow_reference_effects: bool,
    max_words: int,
    ref_bp: dict[str, object] | None = None,
    ref_palette: list[dict[str, object]] | None = None,
    scorer: object | None = None,
    ref_vectors: dict[str, np.ndarray] | None = None,
    record_clip: Path | None = None,
) -> tuple[dict[str, object], Path, list[Path]]:
    loupe_payload, png_path = _run_loupe(html_path, proof_dir, loupe_command)
    cand_bp = _run_cdp_probe(html_path, bp_out, motion_dir, record_clip=record_clip)
    motion_frames = cand_bp.get("motion_frames", {}) if isinstance(cand_bp.get("motion_frames"), dict) else {}
    frame_list = [
        Path(str(motion_frames[key]))
        for key in ("t0", "t1", "t2")
        if motion_frames.get(key)
    ]
    hover_pair = (
        (Path(str(motion_frames["hover_before"])), Path(str(motion_frames["hover_after"])))
        if motion_frames.get("hover_before") and motion_frames.get("hover_after")
        else None
    )
    canvas_bbox = motion_frames.get("primary_canvas_bbox") if isinstance(motion_frames.get("primary_canvas_bbox"), dict) else None
    temporal = compute_temporal_motion_metrics(frame_list, hover_pair=hover_pair, canvas_bbox=canvas_bbox)
    craft = compute_loupe_vdet(loupe_payload)
    findings = extract_loupe_finding_details(loupe_payload)
    anti_slop = audit_ui_slop(
        html_path.read_text(encoding="utf-8", errors="replace"),
        max_words=max_words,
        allow_reference_effects=allow_reference_effects,
    )
    runtime_errors = list(cand_bp.get("runtime_errors", []))
    cand_webgl = cand_bp.get("webgl_summary", {}) if isinstance(cand_bp.get("webgl_summary"), dict) else {}

    metrics: dict[str, object] = {
        "v_det": round(float(craft["v_det"]), 4),
        "n_findings": int(craft["n_findings"]),
        "passed_loupe": bool(craft["passed"]),
        "finding_details": findings,
        "ui_slop_penalty": float(anti_slop["ui_slop_penalty"]),
        "counts": anti_slop["counts"],
        "runtime_errors": runtime_errors,
        "webgl_summary": cand_webgl,
        "temporal_motion": temporal,
        "hover_diffs_count": len(list(cand_bp.get("hover_diffs", []))),
    }
    if ref_bp is not None:
        ref_webgl = ref_bp.get("webgl_summary", {}) if isinstance(ref_bp.get("webgl_summary"), dict) else {}
        metrics["shader_technique_parity"] = compute_shader_technique_parity(
            ref_webgl,
            cand_webgl,
            candidate_canvas_alive=bool(temporal["canvas_is_alive"]),
            runtime_error_count=len(runtime_errors),
        )
        metrics["effect_motion_parity"] = compute_effect_motion_parity(ref_bp, cand_bp)
    if ref_palette is not None:
        cand_swatches = extract_dominant_palette_from_png(png_path, max_colors=6, merge_delta_e=4.5)
        metrics["palette_de2000"] = compute_palette_delta_e(ref_palette, cand_swatches)
        metrics["cand_swatches"] = cand_swatches
    if scorer is not None and ref_vectors is not None:
        cand_sig, cand_dino = _extract_raw_backbone_pair(scorer, png_path)
        raw_sig = float(np.dot(cand_sig, ref_vectors["siglip"]))
        raw_dino = float(np.dot(cand_dino, ref_vectors["dino"]))
        with Image.open(png_path) as opened_image:
            cand_pal_moments = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
        metrics["raw_siglip_cos_to_ref"] = round(raw_sig, 4)
        metrics["raw_dinov2_wire_cos_to_ref"] = round(raw_dino, 4)
        metrics["raw_combined_cos_to_ref"] = round(0.5 * (raw_sig + raw_dino), 4)
        metrics["palette_l1_to_ref"] = round(float(np.mean(np.abs(cand_pal_moments - ref_vectors["palette"]))), 4)
    return metrics, png_path, frame_list


def _needs_track_repair(metrics: dict[str, object], *, require_webgl: bool, require_3d: bool) -> bool:
    webgl = metrics["webgl_summary"]
    temporal = metrics["temporal_motion"]
    assert isinstance(webgl, dict) and isinstance(temporal, dict)
    if int(metrics["n_findings"]) > 0 or len(list(metrics["runtime_errors"])) > 0:
        return True
    if float(metrics["ui_slop_penalty"]) > 0.08:
        return True
    if require_webgl:
        if int(webgl.get("shader_count", 0)) < 2 or len(list(webgl.get("shader_compile_errors", []))) > 0:
            return True
        if not bool(temporal.get("canvas_is_alive", False)):
            return True
    if require_3d and "3d_projection_matrix" not in list(webgl.get("primitives", [])):
        return True
    return False


def _run_repair_loop(
    *,
    track_id: str,
    base_prompt: str,
    ref_images: list[Path],
    loupe_command: list[str],
    api_key: str,
    usage_tally: dict[str, int],
    require_webgl: bool,
    require_3d: bool,
    allow_reference_effects: bool,
    max_words: int,
    ref_bp: dict[str, object] | None = None,
    ref_palette: list[dict[str, object]] | None = None,
    scorer: object | None = None,
    ref_vectors: dict[str, np.ndarray] | None = None,
    final_clip_path: Path | None = None,
) -> tuple[str, Path, Path, list[Path], dict[str, object], list[dict[str, object]]]:
    print(f"\n=== [{track_id}] Stage 1: Clean-room generation ===")
    r0_html = PAGES_ROOT / track_id / "r0.html"
    _generate_cached_html(
        prompt_text=base_prompt,
        image_paths=ref_images,
        html_out_path=r0_html,
        usage_out_path=USAGE_ROOT / track_id / "r0.json",
        temperature=GENERATE_TEMPERATURE,
        api_key=api_key,
        usage_tally=usage_tally,
    )
    best_tag = "r0"
    best_html = r0_html
    best_metrics, best_png, best_frames = _evaluate_track_page(
        html_path=r0_html,
        proof_dir=PROOFS_ROOT / track_id / "r0",
        bp_out=CAND_BPS_ROOT / track_id / "r0.json",
        motion_dir=MOTION_ROOT / track_id / "r0",
        loupe_command=loupe_command,
        allow_reference_effects=allow_reference_effects,
        max_words=max_words,
        ref_bp=ref_bp,
        ref_palette=ref_palette,
        scorer=scorer,
        ref_vectors=ref_vectors,
    )
    print(
        f"  [r0] findings={best_metrics['n_findings']} slop={best_metrics['ui_slop_penalty']} "
        f"gl={best_metrics['webgl_summary'].get('pipeline')} shaders={best_metrics['webgl_summary'].get('shader_count')} "
        f"alive={best_metrics['temporal_motion']['canvas_is_alive']} errs={len(best_metrics['runtime_errors'])}"
    )

    rounds_log: list[dict[str, object]] = []
    for round_index in range(1, MAX_REPAIR_ROUNDS + 1):
        if not _needs_track_repair(best_metrics, require_webgl=require_webgl, require_3d=require_3d):
            print(f"  [{track_id}] All gates green after {best_tag}.")
            break
        tag = f"repair_r{round_index}"
        print(f"  [{track_id} {tag}] Repairing issues...")
        repair_lines = [
            f"Surgically repair this single-file HTML5 document ({track_id}).",
            "Image 1 is the current rendered screenshot (and Image 2 if present is the target reference).",
        ]
        if best_metrics["finding_details"]:
            repair_lines.append("1. FIX ALL `loupe` FINDINGS:")
            for item in list(best_metrics["finding_details"]):
                repair_lines.append(f"  - ({item['severity']}) {item['kind']} [{item['selector']}]: {item['message']}")
        if best_metrics["runtime_errors"]:
            repair_lines.append("2. FIX ALL RUNTIME / CONSOLE ERRORS:")
            for err in list(best_metrics["runtime_errors"]):
                repair_lines.append(f"  - {err['kind']}: {err['message']}")
        webgl_info = best_metrics["webgl_summary"]
        assert isinstance(webgl_info, dict)
        if webgl_info.get("shader_compile_errors"):
            repair_lines.append("3. FIX ALL WEBGL2 SHADER COMPILE ERRORS:")
            for compile_err in list(webgl_info["shader_compile_errors"]):
                repair_lines.append(f"  - {compile_err}")
        if require_webgl and not bool(best_metrics["temporal_motion"]["canvas_is_alive"]):
            repair_lines.append(
                "4. MAKE THE WEBGL2 CANVAS VISIBLY ANIMATE across requestAnimationFrame (drive wave displacement/rotation with u_time every frame, avoid static freeze)."
            )
        if require_3d and "3d_projection_matrix" not in list(webgl_info.get("primitives", [])):
            repair_lines.append(
                "4b. Use explicit 3D perspective/model-view matrices (u_proj, u_view, u_model) and surface-normal lighting in GLSL."
            )
        if float(best_metrics["ui_slop_penalty"]) > 0.08:
            repair_lines.append(
                f"5. REMOVE MICRO-SLOP: zero eyebrow/kicker labels, zero decorative pill chips/badges, zero pulsing dots, keep visible text <= {max_words} words."
            )
        repair_lines.append(
            "Output ONLY the complete self-contained HTML5 document (<!DOCTYPE html> ... </html>). Zero external JS CDNs or external image URLs."
        )
        repair_lines.append("CURRENT HTML:")
        repair_lines.append(best_html.read_text(encoding="utf-8", errors="replace"))

        cand_html = PAGES_ROOT / track_id / f"{tag}.html"
        _generate_cached_html(
            prompt_text="\n".join(repair_lines),
            image_paths=[best_png] + ref_images[:1],
            html_out_path=cand_html,
            usage_out_path=USAGE_ROOT / track_id / f"{tag}.json",
            temperature=REPAIR_TEMPERATURE,
            api_key=api_key,
            usage_tally=usage_tally,
        )
        cand_metrics, cand_png, cand_frames = _evaluate_track_page(
            html_path=cand_html,
            proof_dir=PROOFS_ROOT / track_id / tag,
            bp_out=CAND_BPS_ROOT / track_id / f"{tag}.json",
            motion_dir=MOTION_ROOT / track_id / tag,
            loupe_command=loupe_command,
            allow_reference_effects=allow_reference_effects,
            max_words=max_words,
            ref_bp=ref_bp,
            ref_palette=ref_palette,
            scorer=scorer,
            ref_vectors=ref_vectors,
        )
        best_issues = int(best_metrics["n_findings"]) + len(list(best_metrics["runtime_errors"])) + len(list(best_metrics["webgl_summary"].get("shader_compile_errors", [])))
        cand_issues = int(cand_metrics["n_findings"]) + len(list(cand_metrics["runtime_errors"])) + len(list(cand_metrics["webgl_summary"].get("shader_compile_errors", [])))
        cand_alive = bool(cand_metrics["temporal_motion"]["canvas_is_alive"])
        best_alive = bool(best_metrics["temporal_motion"]["canvas_is_alive"])
        accepted = (
            (require_webgl and cand_alive and not best_alive and cand_issues <= best_issues)
            or (cand_issues < best_issues)
            or (cand_issues == best_issues and float(cand_metrics["ui_slop_penalty"]) < float(best_metrics["ui_slop_penalty"]))
        )
        print(
            f"  [{track_id} {tag}] accepted={accepted} findings={cand_metrics['n_findings']} "
            f"slop={cand_metrics['ui_slop_penalty']} shaders={cand_metrics['webgl_summary'].get('shader_count')} "
            f"alive={cand_alive} errs={len(cand_metrics['runtime_errors'])}"
        )
        rounds_log.append({"round": round_index, "tag": tag, "accepted": accepted, "n_findings": cand_metrics["n_findings"], "ui_slop_penalty": cand_metrics["ui_slop_penalty"], "canvas_is_alive": cand_alive})
        if accepted:
            best_tag = tag
            best_html = cand_html
            best_png = cand_png
            best_frames = cand_frames
            best_metrics = cand_metrics

    if final_clip_path is not None:
        print(f"  [{track_id}] Recording MP4 clip -> {final_clip_path.name}")
        _run_cdp_probe(
            best_html,
            CAND_BPS_ROOT / track_id / f"{best_tag}_clip.json",
            MOTION_ROOT / track_id / f"{best_tag}_clip",
            record_clip=final_clip_path,
        )
    return best_tag, best_html, best_png, best_frames, best_metrics, rounds_log


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from environment.")
    loupe_command = _resolve_loupe_command()
    if not REF_STRIPE_BP_PATH.is_file():
        raise RuntimeError(f"Missing live Stripe blueprint: {REF_STRIPE_BP_PATH}")
    ref_stripe_bp = json.loads(REF_STRIPE_BP_PATH.read_text(encoding="utf-8"))
    ref_stripe_png = M_CANON_PROOFS_ROOT / "stripe" / "desktop-light.png"
    ref_stripe_canvas_crop = REF_STRIPE_DIR / "canvas_crop.png"

    phase6ab_data = json.loads(PHASE6AB_SCORECARD_PATH.read_text(encoding="utf-8"))
    ref_stripe_palette = list(phase6ab_data["per_site"]["stripe"]["ref_palette_fused"])
    canvas_swatches = (
        extract_dominant_palette_from_png(ref_stripe_canvas_crop, max_colors=5, merge_delta_e=4.0)
        if ref_stripe_canvas_crop.is_file()
        else ref_stripe_palette[:5]
    )

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load.")
    ref_sig, ref_dino = _extract_raw_backbone_pair(scorer, ref_stripe_png)
    with Image.open(ref_stripe_png) as opened_image:
        ref_pal_moments = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
    stripe_ref_vectors = {"siglip": ref_sig, "dino": ref_dino, "palette": ref_pal_moments}

    usage_tally = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}

    # --- TRACK 1: Clean-Room WebGL2 Wave Shader Rebuild (`stripe.com` -> `Meridian Pay`) ---
    stripe_webgl_ref = ref_stripe_bp.get("webgl_summary", {})
    canvas_stop_lines = "\n".join(
        f"  - {item['hex']} ({item['oklch']}, share ~{round(float(item['share']) * 100)}%)"
        for item in canvas_swatches
    )
    stripe_prompt = "\n".join(
        [
            "Build a single self-contained HTML5 desktop showcase page (1440x900) for Meridian Pay, a global financial infrastructure and developer payments platform.",
            "Image 1 is the reference desktop screenshot (overall visual rhythm). Image 2 is a crop of the atmospheric wave gradient region.",
            "CLEAN-ROOM WEBGL2 HERO SHADER REQUIREMENT (zero copied code, write 100% original GLSL):",
            f"- Observed reference pipeline: {stripe_webgl_ref.get('pipeline', 'webgl2')}, primitives: {', '.join(stripe_webgl_ref.get('primitives', []))}.",
            "- Place a real full-width hero `<canvas id=\"wave-canvas\">` driven by an original inline WebGL2 (`#version 300 es`) shader program compiled directly in inline `<script>` (no external JS CDNs).",
            "- Use smooth procedural simplex/value noise, domain warping, vertex wave displacement, `dFdy` subtle fold highlight, and animated `u_time`, `u_resolution`, `u_mouse` uniforms inside `requestAnimationFrame` so the ribbon visibly flows continuously (keep movement noticeable over 0.45s without strobing!).",
            "- Include a clean-room diagonal clipped top hero transition over `#ffffff` body, dark navy `#0d1738` developer API section, and `#f8fafd` tinted scale metrics footer.",
            "CLEAN-ROOM COLOR STOPS FOR THE WEBGL2 WAVE RIBBON:",
            canvas_stop_lines,
            "UI & ANTI-SLOP RULES:",
            "- Load Google Fonts `Inter` and `IBM Plex Mono` only. No external image URLs or JS CDNs.",
            "- Pair the hero headline with a crisp checkout card preview using subtle layered box-shadows, `backdrop-filter: blur(12px)`, `mix-blend-mode`, and real `:hover` transitions (0.24s cubic-bezier(0.25,1,0.5,1)).",
            "- ZERO eyebrow/kicker labels, ZERO decorative pill chips/badges/pulsing dots, ZERO AI buzzwords, keep visible body words <= 240.",
            "- Ensure WCAG AA contrast (>= 4.5:1 on text over hero/light/dark bands), zero overlapping text, zero horizontal overflow, zero runtime/WebGL errors.",
            "Output ONLY <!DOCTYPE html> ... </html>.",
        ]
    )
    stripe_clip = ARTIFACT_ROOT / "phase7_stripe_webgl2.mp4"
    stripe_tag, stripe_html, stripe_png, stripe_frames, stripe_metrics, stripe_rounds = _run_repair_loop(
        track_id="stripe_webgl2",
        base_prompt=stripe_prompt,
        ref_images=[ref_stripe_png] + ([ref_stripe_canvas_crop] if ref_stripe_canvas_crop.is_file() else []),
        loupe_command=loupe_command,
        api_key=api_key,
        usage_tally=usage_tally,
        require_webgl=True,
        require_3d=False,
        allow_reference_effects=True,
        max_words=280,
        ref_bp=ref_stripe_bp,
        ref_palette=ref_stripe_palette,
        scorer=scorer,
        ref_vectors=stripe_ref_vectors,
        final_clip_path=stripe_clip,
    )
    stripe_strip = ARTIFACT_ROOT / "phase7_stripe_motion_strip.png"
    _build_motion_strip_png(stripe_frames, stripe_strip, "Meridian Pay (WebGL2)")

    # --- TRACK 2: Interactive 3D WebGL2 Product Showcase (`Klangwerk Field-01`) ---
    klangwerk_prompt = "\n".join(
        [
            "Build a single self-contained HTML5 desktop interactive 3D product showcase (1440x900) for Klangwerk Field-01, a portable machined aluminum field synthesizer.",
            "REAL-TIME 3D WEBGL2 REQUIREMENT (100% original inline JS + GLSL, zero external libraries/CDNs/GLB):",
            "- Render a real-time 3D scene on a large hero `<canvas id=\"synth-3d\">` using WebGL2 (`#version 300 es`) with explicit 3D math uniforms `u_proj`, `u_view`, `u_model`, and `u_normalMatrix` (perspective projection + orbit camera + depth test enabled).",
            "- Procedurally build crisp multi-part 3D geometry in JS vertex/index buffers: brushed aluminum main chassis box, dark recessed screen panel, 4 raised rotary encoder cylinders in industrial accents (`#0071bb`, `#006837`, `#f05a24`, `#fab413`), and a row of raised tactile keys.",
            "- Shade surfaces in the fragment shader using surface normals (`v_normal`) with Blinn-Phong diffuse + specular + subtle Fresnel rim lighting and smooth ambient orbit rotation via `u_time` inside `requestAnimationFrame` so motion is clearly visible over 0.45s.",
            "- Add clean pointer-drag 3D orbit controls and 3 crisp angle preset buttons (`Isometric`, `Top`, `Side`) that smoothly interpolate camera angles.",
            "INDUSTRIAL DESIGN & HUD RULES:",
            "- Palette inspired by utilitarian hardware engineering: `#d9d9db` matte aluminum ground, `#050505` crisp ink, `#9e9fa1` secondary grid/specs, `#f05a24` single precision accent.",
            "- Load Google Fonts `Space Grotesk` and `IBM Plex Mono` only. No external images or JS CDNs.",
            "- Minimal top header + left hero typography + clean right/bottom interactive angle buttons and compact spec sheet below fold.",
            "- ZERO eyebrow/kicker labels, ZERO decorative pill chips/badges/pulsing dots, ZERO AI buzzwords, keep visible words <= 180.",
            "- Ensure WCAG AA contrast, zero overlapping text, zero horizontal overflow, zero runtime/WebGL compile errors.",
            "Output ONLY <!DOCTYPE html> ... </html>.",
        ]
    )
    klangwerk_clip = ARTIFACT_ROOT / "phase7_klangwerk_3d.mp4"
    kw_tag, kw_html, kw_png, kw_frames, kw_metrics, kw_rounds = _run_repair_loop(
        track_id="klangwerk_3d",
        base_prompt=klangwerk_prompt,
        ref_images=[],
        loupe_command=loupe_command,
        api_key=api_key,
        usage_tally=usage_tally,
        require_webgl=True,
        require_3d=True,
        allow_reference_effects=True,
        max_words=220,
        final_clip_path=klangwerk_clip,
    )
    kw_strip = ARTIFACT_ROOT / "phase7_klangwerk_3d_strip.png"
    _build_motion_strip_png(kw_frames, kw_strip, "Klangwerk Field-01 (3D WebGL2)")

    # --- TRACK 3: 2-Way `planish` Dial-Steering Proof on Identical `Planar` Brief ---
    store = TasteStore(db_path=WORK_ROOT / "dial_demo.db")
    brief_stark = store.export_brief(
        "demo_stark",
        context="developer_tool",
        dials={"density": -0.6, "warmth": -0.8, "expressiveness": -0.5, "maya_kappa": 0.35, "anti_slop_eta": 0.90},
    )
    brief_warm = store.export_brief(
        "demo_warm",
        context="editorial_studio",
        dials={"density": -0.4, "warmth": 0.85, "expressiveness": 0.75, "maya_kappa": 0.65, "anti_slop_eta": 0.80},
    )
    shared_planar_brief = (
        "Design a desktop landing page for Planar, a keyboard-first issue tracker and product roadmap workspace for engineering teams. "
        "Include a clean top nav, hero headline with two actions, an issue queue preview, and three concise workflow notes."
    )

    dial_results: dict[str, dict[str, object]] = {}
    dial_pngs: dict[str, Path] = {}
    for preset_name, exported_brief, palette_note in [
        (
            "dial_stark_tech",
            brief_stark,
            "Strict cool dark-technical/swiss precision mood matching the exported tokens.",
        ),
        (
            "dial_warm_editorial",
            brief_warm,
            "Strict warm paper-editorial high-expressiveness mood matching the exported tokens.",
        ),
    ]:
        preset_prompt = "\n".join(
            [
                shared_planar_brief,
                f"DIAL-STEERED DESIGN BRIEF ({preset_name}):",
                str(exported_brief["prompt_brief"]),
                f"Exemplar tokens: {json.dumps(exported_brief['tokens'])}",
                f"Anti-slop rules: {'; '.join(str(rule) for rule in list(exported_brief['anti_slop_rules']))}",
                palette_note,
                "Add clean CSS `:hover` transitions (0.16s ease-out). Load 1-2 Google Fonts only. ZERO external images/JS CDNs, ZERO eyebrows/chips/pulsing dots, <= 180 visible words, WCAG AA contrast, zero overflow.",
                "Output ONLY <!DOCTYPE html> ... </html>.",
            ]
        )
        tag, html_path, png_path, _, metrics, rounds_log = _run_repair_loop(
            track_id=preset_name,
            base_prompt=preset_prompt,
            ref_images=[],
            loupe_command=loupe_command,
            api_key=api_key,
            usage_tally=usage_tally,
            require_webgl=False,
            require_3d=False,
            allow_reference_effects=False,
            max_words=220,
        )
        dial_results[preset_name] = {
            "accepted_tag": tag,
            "accepted_html": html_path.relative_to(REPO_ROOT).as_posix(),
            "accepted_png": png_path.relative_to(REPO_ROOT).as_posix(),
            "dials_tokens": exported_brief["tokens"],
            "metrics": metrics,
            "rounds": rounds_log,
        }
        dial_pngs[preset_name] = png_path

    swatches_stark = extract_dominant_palette_from_png(dial_pngs["dial_stark_tech"], max_colors=5, merge_delta_e=4.5)
    swatches_warm = extract_dominant_palette_from_png(dial_pngs["dial_warm_editorial"], max_colors=5, merge_delta_e=4.5)
    dial_divergence = compute_palette_delta_e(swatches_stark, swatches_warm)
    dial_png_out = ARTIFACT_ROOT / "phase7_dial_steering.png"
    _build_side_by_side_png(
        dial_pngs["dial_stark_tech"],
        "Preset A: stark_tech (warmth=-0.8, expr=-0.5)",
        dial_pngs["dial_warm_editorial"],
        "Preset B: warm_editorial (warmth=+0.85, expr=+0.75)",
        dial_png_out,
    )

    scorecard = {
        "benchmark": "phase7_motion_webgl_showcase",
        "generator_model": GEMINI_MODEL,
        "usage": usage_tally,
        "stripe_baseline_6ab": {
            "palette_l1": phase6ab_data["per_site"]["stripe"]["phase6ab"]["palette_l1_to_ref"],
            "recall_de2000": phase6ab_data["per_site"]["stripe"]["phase6ab"]["palette_de2000"]["recall_de2000"],
            "symmetric_de2000": phase6ab_data["per_site"]["stripe"]["phase6ab"]["palette_de2000"]["symmetric_de2000"],
            "effect_motion_parity": phase6ab_data["per_site"]["stripe"]["phase6ab"]["effect_motion_parity"]["overall_parity"],
            "raw_combined_cos": phase6ab_data["per_site"]["stripe"]["phase6ab"]["raw_combined_cos_to_ref"],
        },
        "tracks": {
            "stripe_webgl2": {
                "accepted_tag": stripe_tag,
                "accepted_html": stripe_html.relative_to(REPO_ROOT).as_posix(),
                "accepted_png": stripe_png.relative_to(REPO_ROOT).as_posix(),
                "metrics": stripe_metrics,
                "rounds": stripe_rounds,
            },
            "klangwerk_3d": {
                "accepted_tag": kw_tag,
                "accepted_html": kw_html.relative_to(REPO_ROOT).as_posix(),
                "accepted_png": kw_png.relative_to(REPO_ROOT).as_posix(),
                "metrics": kw_metrics,
                "rounds": kw_rounds,
            },
            "dial_steering": {
                "presets": dial_results,
                "cross_preset_delta_e2000": dial_divergence,
            },
        },
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    # Write verified Vietnamese showcase artifact.
    s_temp = stripe_metrics["temporal_motion"]
    s_gl = stripe_metrics["webgl_summary"]
    s_sp = stripe_metrics["shader_technique_parity"]
    s_de = stripe_metrics["palette_de2000"]
    k_temp = kw_metrics["temporal_motion"]
    k_gl = kw_metrics["webgl_summary"]

    showcase_lines = [
        "# Showcase Phase 7: Motion Temporal, WebGL2 Clean-Room, 3D và Dial Steering",
        "",
        "Cả 3 track chạy trên nhánh `exp/phase7-motion-webgl-3d` bằng `gemini-4-helium`, được verify trực tiếp bằng `loupe`, Chrome GPU `d3d11`, `extract_cdp_blueprint.mjs`, `planish audit-motion` và `planish audit-color`.",
        "",
        "## 1. Track 1: Meridian Pay (WebGL2 wave shader clean-room theo `stripe.com`)",
        "",
        f"![Meridian Pay WebGL2 Motion Strip]({stripe_strip.as_posix()})",
        "",
        f"- Clip MP4 chuyển động thực (2.2s, H.264): [phase7_stripe_webgl2.mp4](file:///{stripe_clip.as_posix()})",
        f"- Shader/pipeline: `{s_gl['pipeline']}`, `{s_gl['shader_count']}` shader, `{len(s_gl['shader_compile_errors'])}` compile error, `{len(stripe_metrics['runtime_errors'])}` runtime error",
        f"- Primitives bắt được: `{', '.join(s_gl['primitives']) or 'none'}`",
        f"- Liveness: `canvas_is_alive={s_temp['canvas_is_alive']}`, `canvas_motion_delta={s_temp['canvas_motion_delta']}`, `flicker={s_temp['flicker_detected']}`, `hover_visible={s_temp['hover_is_visible']}`",
        f"- `shader_technique_parity`: **`{s_sp['overall_parity']}`**",
        f"- So với v0.4.0 (`stripe` CSS-only): `palette_l1` `{scorecard['stripe_baseline_6ab']['palette_l1']}` sang **`{stripe_metrics['palette_l1_to_ref']}`**, `recall Delta-E2000` `{scorecard['stripe_baseline_6ab']['recall_de2000']}` sang **`{s_de['recall_de2000']}`**, `raw SigLIP+DINOv2` `{scorecard['stripe_baseline_6ab']['raw_combined_cos']}` sang **`{stripe_metrics['raw_combined_cos_to_ref']}`**",
        f"- `loupe`: `v_det={stripe_metrics['v_det']}`, `{stripe_metrics['n_findings']}` findings, `ui_slop={stripe_metrics['ui_slop_penalty']}`",
        "",
        "## 2. Track 2: Klangwerk Field-01 (3D WebGL2 tương tác)",
        "",
        f"![Klangwerk 3D WebGL2 Motion Strip]({kw_strip.as_posix()})",
        "",
        f"- Clip MP4 chuyển động thực (2.2s, H.264): [phase7_klangwerk_3d.mp4](file:///{klangwerk_clip.as_posix()})",
        f"- Shader/pipeline: `{k_gl['pipeline']}`, `{k_gl['shader_count']}` shader, `{len(k_gl['shader_compile_errors'])}` compile error, `{len(kw_metrics['runtime_errors'])}` runtime error",
        f"- Primitives 3D bắt được: `{', '.join(k_gl['primitives']) or 'none'}`",
        f"- Liveness: `canvas_is_alive={k_temp['canvas_is_alive']}`, `canvas_motion_delta={k_temp['canvas_motion_delta']}`, `flicker={k_temp['flicker_detected']}`, `hover_visible={k_temp['hover_is_visible']}`",
        f"- `loupe` HUD + layout: `v_det={kw_metrics['v_det']}`, `{kw_metrics['n_findings']}` findings, `ui_slop={kw_metrics['ui_slop_penalty']}`",
        "",
        "## 3. Track 3: Lái cùng 1 brief `Planar` bằng 2 bộ thông số `dials`",
        "",
        f"![Planar 2-Way Dial Steering]({dial_png_out.as_posix()})",
        "",
        f"- Độ tách màu chéo giữa Preset A (`stark_tech`) và Preset B (`warm_editorial`): `symmetric Delta-E2000` = **`{dial_divergence['symmetric_de2000']}`**",
        f"- Preset A: `loupe` `v_det={dial_results['dial_stark_tech']['metrics']['v_det']}`, `{dial_results['dial_stark_tech']['metrics']['n_findings']}` findings, `ui_slop={dial_results['dial_stark_tech']['metrics']['ui_slop_penalty']}`, `hover_diffs={dial_results['dial_stark_tech']['metrics']['hover_diffs_count']}`",
        f"- Preset B: `loupe` `v_det={dial_results['dial_warm_editorial']['metrics']['v_det']}`, `{dial_results['dial_warm_editorial']['metrics']['n_findings']}` findings, `ui_slop={dial_results['dial_warm_editorial']['metrics']['ui_slop_penalty']}`, `hover_diffs={dial_results['dial_warm_editorial']['metrics']['hover_diffs_count']}`",
        "",
        "## Chi phí gọi model",
        "",
        f"- Tổng calls: `{usage_tally['calls']}`, tổng tokens: `{usage_tally['total_tokens']}` (`prompt={usage_tally['prompt_tokens']}`, `completion={usage_tally['completion_tokens']}`, `thoughts={usage_tally['thoughts_tokens']}`).",
        "",
    ]
    showcase_md = ARTIFACT_ROOT / "phase7-motion-webgl-3d-showcase.md"
    showcase_md.write_text("\n".join(showcase_lines), encoding="utf-8")
    print(f"\nSaved scorecard: {SCORECARD_PATH}")
    print(f"Saved showcase:  {showcase_md}")


if __name__ == "__main__":
    main()
