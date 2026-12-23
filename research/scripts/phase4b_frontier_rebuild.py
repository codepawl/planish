"""Phase 4B: Unbiased Frontier Website Rebuild / Taste-Transfer Benchmark for `planish`.

Compares blind generation against `planish` reference-anchored generation on
four iconic frontier sites from `M_canon` (`linear`, `teenage_engineering`,
`rauno`, `stripe`) using a single frozen frontier generator (`gemini-4-helium`,
`thinkingLevel: "medium"`) with Google Fonts unlocked for BOTH arms.

Fairness & anti-cheat controls:
1. Brand-neutral content specs (no target brand names or domains in prompts).
2. Zero screenshots sent to the LLM.
3. Arm B (`helium_planish_ref`) receives ONLY programmatically extracted pixel
   palette, luminance polarity, whitespace/symmetry/edge telemetry, and the
   nearest `catalog.json` font/spacing character (derived purely from
   `data/m_canon/proofs/<id>/desktop-light.png` + `fixtures/calibration/m_canon.json`).
4. Craft-first lexicographic ranking: `(passed_loupe, -hard_fail, ref_align_score + 0.15 * v_det, v_det)`.
5. Craft-only gated refine: runs `r2_refined` ONLY when `n_findings > 0`, and
   accepts it ONLY when craft improves without losing > 0.08 `ref_align_score`.
6. Independent external verification via frozen raw `SigLIP 768-d` + `DINOv2
   wireframe 768-d` cosine similarity to the real target reference screenshot.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import os
import random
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
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.calibration import load_catalog, load_exemplar_embeddings, load_m_canon
from planish.inference import get_ui_scorer
from planish.ui_features import compute_loupe_vdet, extract_palette_moments, make_wireframe_view

M_CANON_PROOFS_ROOT = REPO_ROOT / "data" / "m_canon" / "proofs"
WORK_ROOT = REPO_ROOT / "data" / "phase4b_frontier_rebuild"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
WINNER_PROOFS_ROOT = WORK_ROOT / "winner_proofs"
BALLOT_PRIMARY_ROOT = WORK_ROOT / "ballot_primary"
ANSWER_KEY_PATH = WORK_ROOT / "answer_key.json"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase4b_frontier_rebuild.json"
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

CANDIDATE_COUNT = 4
CANDIDATE_TEMPERATURE = 0.8
REFINE_TEMPERATURE = 0.4
INITIAL_MAX_OUTPUT_TOKENS = 24576
RETRY_MAX_OUTPUT_TOKENS = 32768
MAX_WORKERS = 3
BLANK_STD_THRESHOLD = 3.0
LOUPE_WAIT_MS = 1200

SITES: list[dict[str, str]] = [
    {
        "id": "linear",
        "short_id": "s01",
        "label": "Linear",
        "domain": "linear.app",
        "brief": (
            "Design a desktop landing page for Planar, a keyboard-first issue tracker and "
            "product roadmap workspace for high-velocity engineering teams. Include a clean "
            "top navigation bar, crisp headline with restrained primary and secondary actions, "
            "a realistic interactive-looking product window preview showing an active issue "
            "queue and cycle sidebar, three concise workflow capability sections (triage, "
            "cycles, roadmaps), and a quiet footer."
        ),
    },
    {
        "id": "teenage_engineering",
        "short_id": "s02",
        "label": "Teenage Engineering",
        "domain": "teenage.engineering",
        "brief": (
            "Design a desktop showcase page for Klangwerk, an industrial audio hardware studio "
            "building portable field synthesizers, wireless studio monitors, and modular mixers. "
            "Include a minimalist utilitarian header, a hero featuring a detailed bespoke inline "
            "SVG hardware synthesizer chassis illustration with knobs, LEDs, and micro display, "
            "a crisp catalog grid of modular audio instruments with model codes and prices, and "
            "a compact technical specification sheet."
        ),
    },
    {
        "id": "rauno",
        "short_id": "s03",
        "label": "Rauno Freiberg",
        "domain": "rauno.me",
        "brief": (
            "Design a desktop personal portfolio and interaction craft archive for Soren Lind, "
            "an independent design engineer focused on tactile interfaces and motion precision. "
            "Include a quiet minimal header with name and one-line bio, a curated visual gallery "
            "of UI micro-interaction experiments rendered as crisp inline SVG/CSS interface "
            "studies, a chronological essays and notes list with years, and an understated colophon."
        ),
    },
    {
        "id": "stripe",
        "short_id": "s04",
        "label": "Stripe",
        "domain": "stripe.com",
        "brief": (
            "Design a desktop landing page for Meridian Pay, a global financial infrastructure "
            "and developer payments platform. Include a refined top navigation bar, a strong "
            "editorial hero paired with a realistic checkout and payment-flow interface preview "
            "plus subtle atmospheric geometric artwork, a modular overview of payments/billing/"
            "connect capabilities, a realistic API code snippet with response JSON, and a crisp "
            "platform scale metrics strip."
        ),
    },
]

SHARED_HTML_CONSTRAINT = (
    "Output ONLY a single complete, valid, self-contained HTML5 document starting with "
    "<!DOCTYPE html> and ending with </html>. Put all CSS inside a single inline <style> tag. "
    "You MAY load 1 or 2 real webfont families from https://fonts.googleapis.com/css2?... "
    "(such as Inter, IBM Plex Mono, JetBrains Mono, Space Grotesk, Instrument Serif, Newsreader, "
    "DM Sans, or Geist) with clean system fallback stacks. Do NOT load any external image URLs "
    "or external JavaScript CDNs; create all visual graphics with crisp inline SVG and CSS. "
    "Target a 1440x900 desktop viewport with frontier-grade typographic hierarchy, zero "
    "horizontal overflow, zero overlapping text, WCAG AA contrast (>= 4.5:1 body text), and "
    "realistic domain copy (no lorem ipsum). Do NOT wrap output in commentary outside the HTML."
)


def _rgb_to_hex(rgb_tuple: tuple[int, int, int]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    red, green, blue = rgb_tuple
    return f"#{int(red):02x}{int(green):02x}{int(blue):02x}"


def _relative_luminance(rgb_tuple: tuple[int, int, int]) -> float:
    channels = []
    for channel in rgb_tuple:
        normalized = channel / 255.0
        linear = normalized / 12.92 if normalized <= 0.03928 else ((normalized + 0.055) / 1.055) ** 2.4
        channels.append(linear)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(first_rgb: tuple[int, int, int], second_rgb: tuple[int, int, int]) -> float:
    lum_first = _relative_luminance(first_rgb)
    lum_second = _relative_luminance(second_rgb)
    brighter = max(lum_first, lum_second)
    darker = min(lum_first, lum_second)
    return (brighter + 0.05) / (darker + 0.05)


def _rgb_saturation(rgb_tuple: tuple[int, int, int]) -> float:
    red, green, blue = [channel / 255.0 for channel in rgb_tuple]
    maximum = max(red, green, blue)
    minimum = min(red, green, blue)
    if maximum <= 1e-6:
        return 0.0
    return (maximum - minimum) / maximum


def _extract_reference_visual_profile(
    png_path: Path,
    canon_entry: dict[str, object],
    catalog_by_id: dict[str, dict[str, object]],
    exemplar_embeddings: dict[str, dict[str, object]],
) -> dict[str, object]:
    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").copy()

    small_rgb = np.asarray(rgb_image.resize((320, 180), Image.Resampling.BILINEAR), dtype=np.uint8)
    height, width, _ = small_rgb.shape

    # Determine canvas ground color from the outer 12% border margins.
    border_mask = np.zeros((height, width), dtype=bool)
    margin_y = max(1, int(height * 0.12))
    margin_x = max(1, int(width * 0.12))
    border_mask[:margin_y, :] = True
    border_mask[-margin_y:, :] = True
    border_mask[:, :margin_x] = True
    border_mask[:, -margin_x:] = True
    border_pixels = small_rgb[border_mask]
    border_quantized = (border_pixels // 8) * 8
    unique_border, counts_border = np.unique(border_quantized, axis=0, return_counts=True)
    ground_rgb = tuple(int(component) for component in unique_border[int(np.argmax(counts_border))])

    # Quantize full image into 8 dominant palette clusters.
    quantized_image = rgb_image.resize((320, 180), Image.Resampling.BILINEAR).quantize(
        colors=8,
        method=Image.Quantize.MEDIANCUT,
    )
    palette_raw = quantized_image.getpalette()[:24]
    cluster_indices, cluster_counts = np.unique(np.asarray(quantized_image), return_counts=True)
    total_pixels = float(np.sum(cluster_counts))
    clusters: list[tuple[tuple[int, int, int], float]] = []
    for cluster_id, pixel_count in zip(cluster_indices.tolist(), cluster_counts.tolist()):
        base_offset = cluster_id * 3
        color_rgb = (
            int(palette_raw[base_offset]),
            int(palette_raw[base_offset + 1]),
            int(palette_raw[base_offset + 2]),
        )
        clusters.append((color_rgb, pixel_count / total_pixels))
    clusters.sort(key=lambda item: item[1], reverse=True)

    ground_array = np.array(ground_rgb, dtype=np.float32)
    surface_rgb = ground_rgb
    for color_rgb, fraction in clusters:
        distance = float(np.linalg.norm(np.array(color_rgb, dtype=np.float32) - ground_array))
        if fraction >= 0.03 and 14.0 <= distance <= 95.0:
            surface_rgb = color_rgb
            break
    if surface_rgb == ground_rgb:
        shift = 16 if _relative_luminance(ground_rgb) < 0.35 else -12
        surface_rgb = tuple(max(0, min(255, channel + shift)) for channel in ground_rgb)

    polarity = "dark" if _relative_luminance(ground_rgb) < 0.35 else "light"
    ink_candidates = [color_rgb for color_rgb, _ in clusters if _contrast_ratio(color_rgb, ground_rgb) >= 4.5]
    if ink_candidates:
        ink_candidates.sort(key=lambda color_rgb: _contrast_ratio(color_rgb, ground_rgb), reverse=True)
        ink_rgb = ink_candidates[0]
    else:
        ink_rgb = (244, 244, 245) if polarity == "dark" else (20, 20, 24)

    chromatic_clusters = [
        (color_rgb, fraction, _rgb_saturation(color_rgb))
        for color_rgb, fraction in clusters
        if fraction >= 0.004
        and _rgb_saturation(color_rgb) >= 0.18
        and _contrast_ratio(color_rgb, ground_rgb) >= 1.5
    ]
    chromatic_clusters.sort(key=lambda item: (item[2], item[1]), reverse=True)
    accent_rgb = chromatic_clusters[0][0] if chromatic_clusters else ink_rgb
    accent_mode = "chromatic" if chromatic_clusters else "monochrome"

    palette_moments = extract_palette_moments(rgb_image)
    open_distance = np.linalg.norm(small_rgb.astype(np.float32) - ground_array[None, None, :], axis=2)
    whitespace_ratio = float(np.mean(open_distance <= 20.0))

    wire_array = np.asarray(make_wireframe_view(rgb_image).convert("L"), dtype=np.float32) / 255.0
    edge_density = float(np.std(wire_array))
    midpoint_x = wire_array.shape[1] // 2
    left_half = wire_array[:, :midpoint_x]
    right_half_flipped = np.fliplr(wire_array[:, -midpoint_x:])
    symmetry_score = float(max(0.0, 1.0 - np.mean(np.abs(left_half - right_half_flipped)) * 2.5))
    third_y = wire_array.shape[0] // 3
    band_weights = [
        round(float(np.std(wire_array[:third_y, :])), 3),
        round(float(np.std(wire_array[third_y : 2 * third_y, :])), 3),
        round(float(np.std(wire_array[2 * third_y :, :])), 3),
    ]

    ref_taste_vec = np.asarray(canon_entry["taste_embedding"], dtype=np.float64)
    ref_taste_vec = ref_taste_vec / max(float(np.linalg.norm(ref_taste_vec)), 1e-8)
    nearest_exemplar_id = ""
    best_cosine = -2.0
    for exemplar_id, entry in exemplar_embeddings.items():
        exemplar_vec = np.asarray(entry.get("taste_embedding", []), dtype=np.float64)
        if exemplar_vec.shape[0] != 32:
            continue
        exemplar_vec = exemplar_vec / max(float(np.linalg.norm(exemplar_vec)), 1e-8)
        cosine_value = float(np.dot(ref_taste_vec, exemplar_vec))
        if cosine_value > best_cosine:
            best_cosine = cosine_value
            nearest_exemplar_id = exemplar_id

    exemplar_tokens = catalog_by_id.get(nearest_exemplar_id, {}).get("tokens", {})
    top_palette_hex = [
        {"hex": _rgb_to_hex(color_rgb), "coverage": round(fraction, 3)}
        for color_rgb, fraction in clusters[:5]
    ]

    return {
        "polarity": polarity,
        "ground_hex": _rgb_to_hex(ground_rgb),
        "surface_hex": _rgb_to_hex(surface_rgb),
        "ink_hex": _rgb_to_hex(ink_rgb),
        "accent_hex": _rgb_to_hex(accent_rgb),
        "accent_mode": accent_mode,
        "top_palette": top_palette_hex,
        "mean_luminance": round(float(palette_moments[0]), 3),
        "luminance_std": round(float(palette_moments[1]), 3),
        "mean_saturation": round(float(palette_moments[2]), 3),
        "contrast_span": round(float(palette_moments[11]), 3),
        "whitespace_ratio": round(whitespace_ratio, 3),
        "edge_density": round(edge_density, 3),
        "symmetry_score": round(symmetry_score, 3),
        "band_visual_weight": band_weights,
        "nearest_exemplar_id": nearest_exemplar_id,
        "spacing_character": str(exemplar_tokens.get("spacing", "balanced")),
        "radius_character": str(exemplar_tokens.get("radius", "6px")),
        "font_voice": "serif-editorial" if "serif" in str(exemplar_tokens.get("font_display", "")).lower() else "sans-or-mono-precision",
        "palette_moments_vec": [round(float(value), 5) for value in palette_moments[:5].tolist()],
    }


def _format_reference_telemetry_block(profile: dict[str, object]) -> str:
    palette_summary = ", ".join(
        f"{item['hex']} ({int(round(float(item['coverage']) * 100))}%)"
        for item in profile["top_palette"]
    )
    band_top, band_mid, band_bottom = profile["band_visual_weight"]
    return "\n".join(
        [
            "TARGET DESIGN TELEMETRY (extracted automatically from a frontier reference design):",
            f"- Surface polarity: {profile['polarity']} (mean luminance {profile['mean_luminance']:.2f}, contrast span {profile['contrast_span']:.2f})",
            f"- Extracted ground hex: {profile['ground_hex']} | secondary surface hex: {profile['surface_hex']} | primary ink hex: {profile['ink_hex']}",
            f"- Accent character: {profile['accent_mode']} ({profile['accent_hex']}, mean saturation {profile['mean_saturation']:.2f})",
            f"- Dominant color clusters by area: {palette_summary}",
            f"- Spatial rhythm: whitespace/open-ground ratio ~{int(round(float(profile['whitespace_ratio']) * 100))}%, edge density {profile['edge_density']:.2f}, horizontal symmetry {profile['symmetry_score']:.2f}",
            f"- Vertical visual weight (top/mid/bottom thirds): {band_top:.2f} / {band_mid:.2f} / {band_bottom:.2f}",
            f"- Typography & geometry character: {profile['font_voice']}, spacing={profile['spacing_character']}, corner-radius tendency={profile['radius_character']}",
            "Craft discipline:",
            "- Honor the extracted ground polarity, color restraint, accent proportion, and whitespace ratio.",
            "- Build crisp hierarchy and realistic UI polish without heavy drop shadows, neon glows, or floating boilerplate pills.",
        ]
    )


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


def _gemini_request(
    prompt_text: str,
    *,
    temperature: float,
    max_output_tokens: int,
    api_key: str,
) -> tuple[str, dict[str, object]]:
    body_payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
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
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=180) as http_response:
                parsed = json.loads(http_response.read().decode("utf-8"))
            candidates = parsed.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Empty Gemini candidates: {str(parsed)[:240]}")
            first_candidate = candidates[0]
            finish_reason = str(first_candidate.get("finishReason", ""))
            parts = first_candidate.get("content", {}).get("parts", [])
            raw_text = "".join(
                str(part.get("text", ""))
                for part in parts
                if not part.get("thought", False)
            )
            usage = parsed.get("usageMetadata", {})
            usage_record: dict[str, object] = {
                "model": GEMINI_MODEL,
                "thinking_level": THINKING_LEVEL,
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
                "total_tokens": int(usage.get("totalTokenCount", 0)),
                "finish_reason": finish_reason,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            return raw_text, usage_record
        except urllib.error.HTTPError as http_error:
            error_body = http_error.read().decode("utf-8", errors="replace")[:260]
            last_error = f"HTTP {http_error.code}: {error_body}"
            if http_error.code in (429, 500, 502, 503, 504) and attempt < len(backoff_seconds):
                time.sleep(backoff_seconds[attempt])
                continue
            raise RuntimeError(f"Gemini API error ({last_error})") from http_error
        except (urllib.error.URLError, TimeoutError, OSError) as net_error:
            last_error = f"{type(net_error).__name__}: {net_error}"
            if attempt < len(backoff_seconds):
                time.sleep(backoff_seconds[attempt])
                continue
            raise RuntimeError(f"Gemini network error ({last_error})") from net_error

    raise RuntimeError(f"Gemini call exhausted retries: {last_error}")


def _generate_cached_html(
    *,
    prompt_text: str,
    html_out_path: Path,
    usage_out_path: Path,
    temperature: float,
    api_key: str,
) -> dict[str, object]:
    if html_out_path.is_file() and html_out_path.stat().st_size > 200 and usage_out_path.is_file():
        return json.loads(usage_out_path.read_text(encoding="utf-8"))

    html_out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text, usage_record = _gemini_request(
        prompt_text,
        temperature=temperature,
        max_output_tokens=INITIAL_MAX_OUTPUT_TOKENS,
        api_key=api_key,
    )
    cleaned_html = _strip_html_fences(raw_text)
    cumulative_prompt = int(usage_record["prompt_tokens"])
    cumulative_completion = int(usage_record["completion_tokens"])
    cumulative_thoughts = int(usage_record["thoughts_tokens"])
    retried = False

    if (
        usage_record["finish_reason"] == "MAX_TOKENS"
        or "</html>" not in cleaned_html.lower()
    ):
        retried = True
        retry_text, retry_usage = _gemini_request(
            prompt_text + "\nKeep CSS concise so the full HTML finishes cleanly before </html>.",
            temperature=max(0.2, temperature - 0.15),
            max_output_tokens=RETRY_MAX_OUTPUT_TOKENS,
            api_key=api_key,
        )
        cleaned_html = _strip_html_fences(retry_text)
        cumulative_prompt += int(retry_usage["prompt_tokens"])
        cumulative_completion += int(retry_usage["completion_tokens"])
        cumulative_thoughts += int(retry_usage["thoughts_tokens"])
        usage_record["finish_reason"] = retry_usage["finish_reason"]

    if "</html>" not in cleaned_html.lower():
        cleaned_html = cleaned_html + "\n</body>\n</html>\n"

    html_out_path.write_text(cleaned_html, encoding="utf-8")
    final_usage: dict[str, object] = {
        "model": GEMINI_MODEL,
        "thinking_level": THINKING_LEVEL,
        "prompt_tokens": cumulative_prompt,
        "completion_tokens": cumulative_completion,
        "thoughts_tokens": cumulative_thoughts,
        "total_tokens": cumulative_prompt + cumulative_completion + cumulative_thoughts,
        "finish_reason": usage_record["finish_reason"],
        "temperature": temperature,
        "retried_truncation": retried,
        "bytes": html_out_path.stat().st_size,
    }
    usage_out_path.write_text(json.dumps(final_usage, indent=2), encoding="utf-8")
    return final_usage


def _resolve_loupe_command() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "").strip()
    if candidate:
        if candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
            node_path = shutil.which("node")
            if node_path:
                return [node_path, candidate]
        elif Path(candidate).exists():
            return [candidate]
    on_path = shutil.which("loupe")
    if on_path:
        return [on_path]
    raise FileNotFoundError("loupe binary not found; set LOUPE_BIN.")


def _image_rgb_std(png_path: Path) -> float:
    with Image.open(png_path) as opened_image:
        rgb_array = np.asarray(opened_image.convert("RGB"), dtype=np.float32)
    return float(np.std(rgb_array))


def _capture_loupe_vdet_and_png(
    html_path: Path,
    proof_folder: Path,
    loupe_command: list[str],
) -> dict[str, object]:
    png_path = proof_folder / "desktop-light.png"
    report_path = proof_folder / "loupe_report.json"
    if png_path.is_file() and report_path.is_file():
        cached_report = json.loads(report_path.read_text(encoding="utf-8"))
        cached_report["png_path"] = str(png_path)
        return cached_report

    proof_folder.mkdir(parents=True, exist_ok=True)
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
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    raw_stdout = completed.stdout.strip()
    if not raw_stdout:
        raise RuntimeError(f"loupe returned empty output for {html_path.name}: {completed.stderr[:220]}")
    payload = json.loads(raw_stdout)
    craft = compute_loupe_vdet(payload)
    if not png_path.is_file():
        raise RuntimeError(f"loupe did not emit desktop-light.png for {html_path.name}")
    rgb_std = _image_rgb_std(png_path)
    report: dict[str, object] = {
        "craft": craft,
        "rgb_std": round(rgb_std, 3),
        "is_blank": bool(rgb_std < BLANK_STD_THRESHOLD),
        "png_path": str(png_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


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


def _score_against_reference(
    scorer: object,
    png_path: Path,
    html_path: Path,
    loupe_craft: dict[str, object],
    ref_taste_vec: np.ndarray,
    ref_style_vec: np.ndarray,
    ref_palette_moments: np.ndarray,
    ref_siglip_raw: np.ndarray,
    ref_dino_raw: np.ndarray,
) -> dict[str, object]:
    neural = scorer.score_image(png_path, html_path=html_path)
    cand_taste = np.asarray(neural["taste_embedding"], dtype=np.float64)
    cand_taste = cand_taste / max(float(np.linalg.norm(cand_taste)), 1e-8)
    cand_style = np.asarray(neural["style_embedding"], dtype=np.float64)
    cand_style = cand_style / max(float(np.linalg.norm(cand_style)), 1e-8)

    with Image.open(png_path) as opened_image:
        cand_palette = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)

    taste_sim = float(np.clip(0.5 * (1.0 + float(np.dot(cand_taste, ref_taste_vec))), 0.0, 1.0))
    style_sim = float(np.clip(0.5 * (1.0 + float(np.dot(cand_style, ref_style_vec))), 0.0, 1.0))
    palette_l1 = float(np.mean(np.abs(cand_palette - ref_palette_moments)))
    palette_sim = float(max(0.0, 1.0 - palette_l1 * 2.5))
    ref_align_score = float(0.40 * taste_sim + 0.40 * style_sim + 0.20 * palette_sim)

    cand_siglip_raw, cand_dino_raw = _extract_raw_backbone_pair(scorer, png_path)
    raw_siglip_cos = float(np.dot(cand_siglip_raw, ref_siglip_raw))
    raw_dino_cos = float(np.dot(cand_dino_raw, ref_dino_raw))
    raw_combined_cos = float(0.5 * (raw_siglip_cos + raw_dino_cos))

    return {
        "v_det": round(float(loupe_craft["v_det"]), 4),
        "n_findings": int(loupe_craft["n_findings"]),
        "n_warnings": int(loupe_craft["n_warnings"]),
        "hard_fail": bool(loupe_craft["hard_fail"]),
        "passed_loupe": bool(loupe_craft["passed"]),
        "finding_counts": dict(loupe_craft["finding_counts"]),
        "craft_pred": round(float(neural["craft_pred"]), 4),
        "slop_prob": round(float(neural["slop_prob"]), 4),
        "human_taste_loaded": bool(neural.get("human_taste_loaded", False)),
        "device": str(neural["device"]),
        "taste_sim": round(taste_sim, 4),
        "style_sim": round(style_sim, 4),
        "palette_l1_to_ref": round(palette_l1, 4),
        "palette_sim": round(palette_sim, 4),
        "ref_align_score": round(ref_align_score, 4),
        "raw_siglip_cos_to_ref": round(raw_siglip_cos, 4),
        "raw_dinov2_wire_cos_to_ref": round(raw_dino_cos, 4),
        "raw_combined_cos_to_ref": round(raw_combined_cos, 4),
    }


def _craft_first_sort_key(metrics: dict[str, object]) -> tuple[int, int, float, float]:
    return (
        int(bool(metrics["passed_loupe"])),
        -int(bool(metrics["hard_fail"])),
        round(float(metrics["ref_align_score"]) + 0.15 * float(metrics["v_det"]), 6),
        float(metrics["v_det"]),
    )


def _vdet_sort_key(metrics: dict[str, object]) -> tuple[float, int]:
    return (float(metrics["v_det"]), -int(metrics["n_findings"]))


def _build_neutral_prompt(site_spec: dict[str, str]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    return "\n\n".join([site_spec["brief"], SHARED_HTML_CONSTRAINT])


def _build_planish_ref_prompt(site_spec: dict[str, str], profile: dict[str, object]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    return "\n\n".join(
        [
            site_spec["brief"],
            _format_reference_telemetry_block(profile),
            SHARED_HTML_CONSTRAINT,
        ]
    )


def _build_craft_refine_prompt(
    site_spec: dict[str, str],
    profile: dict[str, object],
    draft_html: str,
    metrics: dict[str, object],
) -> str:
    finding_lines = [
        f"- Fix {count} `{kind}` finding(s) reported by deterministic Chromium audit."
        for kind, count in dict(metrics["finding_counts"]).items()
    ]
    return "\n\n".join(
        [
            site_spec["brief"],
            _format_reference_telemetry_block(profile),
            "CRAFT-ONLY REPAIR PASS:\n"
            + f"Current deterministic score: v_det={metrics['v_det']:.3f}, findings={metrics['n_findings']}.\n"
            + "\n".join(finding_lines)
            + "\nFix ONLY these layout/contrast/overflow/alignment findings while preserving the existing visual identity, palette, typography, and layout composition.",
            "EXISTING HTML DRAFT TO REPAIR:\n```html\n" + draft_html + "\n```",
            SHARED_HTML_CONSTRAINT,
        ]
    )


def _render_ballot_html(
    *,
    title: str,
    subtitle: str,
    items: list[dict[str, str]],
) -> str:
    serialized_items = json.dumps(items, ensure_ascii=False).replace("</script", "<\\/script")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #111114;
    color: #f4f4f5;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
  }}
  .page {{ max-width: 1760px; margin: 0 auto; padding: 20px 24px 120px; }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
    padding-bottom: 16px;
    margin-bottom: 16px;
  }}
  .title {{ margin: 0 0 6px; font-size: 18px; font-weight: 600; color: #ffffff; }}
  .subtitle {{ margin: 0; font-size: 13px; color: #a1a1aa; line-height: 1.5; max-width: 64ch; }}
  .progress {{ font-size: 13px; color: #e4e4e7; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .ref-block {{
    background: #18181c;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 18px;
    max-width: 920px;
    margin-left: auto;
    margin-right: auto;
  }}
  .ref-head, .pane-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 12px;
    font-size: 12px;
    color: #d4d4d8;
    background: rgba(255, 255, 255, 0.03);
  }}
  .ref-block img, .pane-body img {{ display: block; width: 100%; height: auto; }}
  .compare-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
  .pane {{
    background: #18181c;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 6px;
    overflow: hidden;
  }}
  .pane[data-selected="true"] {{ border-color: #ffffff; box-shadow: 0 0 0 1px #ffffff; }}
  .pane-body {{ overflow: auto; background: #0c0c0e; }}
  .dock {{
    position: fixed;
    left: 50%;
    bottom: 20px;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 6px;
    border-radius: 999px;
    background: rgba(17, 17, 20, 0.94);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
    backdrop-filter: blur(12px);
    z-index: 20;
  }}
  .dock button {{
    height: 34px;
    padding: 0 14px;
    border-radius: 999px;
    border: 0;
    background: transparent;
    color: #d4d4d8;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }}
  .dock button:hover {{ background: rgba(255, 255, 255, 0.10); color: #ffffff; }}
  .dock button[data-active="true"] {{ background: #ffffff; color: #111114; }}
  .dock .sep {{ width: 1px; height: 18px; background: rgba(255, 255, 255, 0.16); margin: 0 2px; }}
  .hint {{ margin-top: 12px; font-size: 12px; color: #a1a1aa; text-align: center; }}
  .toast {{
    position: fixed;
    right: 24px;
    bottom: 24px;
    padding: 10px 14px;
    border-radius: 6px;
    background: #ffffff;
    color: #111114;
    font-size: 12px;
    font-weight: 600;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease;
  }}
  .toast.visible {{ opacity: 1; }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <h1 class="title">{html.escape(title)}</h1>
      <p class="subtitle">{html.escape(subtitle)}</p>
    </div>
    <div class="progress" id="progress-label">0 / 0 voted</div>
  </div>
  <div class="ref-block">
    <div class="ref-head"><span id="ref-title">Target Reference</span><span id="ref-domain"></span></div>
    <img id="img-ref" alt="Target reference website" />
  </div>
  <div class="compare-grid">
    <div class="pane" id="pane-left">
      <div class="pane-head"><span>Option 1 (Left)</span><span id="status-left"></span></div>
      <div class="pane-body"><img id="img-left" alt="Left candidate" /></div>
    </div>
    <div class="pane" id="pane-right">
      <div class="pane-head"><span>Option 2 (Right)</span><span id="status-right"></span></div>
      <div class="pane-body"><img id="img-right" alt="Right candidate" /></div>
    </div>
  </div>
  <div class="hint">Keys: 1 Left matches target craft better | 2 Right matches better | T Tie | Left/Right arrows Navigate</div>
</div>
<nav class="dock" aria-label="Voting controls">
  <button type="button" id="btn-prev">Prev</button>
  <span class="sep"></span>
  <button type="button" id="btn-left">1: Left</button>
  <button type="button" id="btn-tie">T: Tie</button>
  <button type="button" id="btn-right">2: Right</button>
  <span class="sep"></span>
  <button type="button" id="btn-next">Next</button>
  <span class="sep"></span>
  <button type="button" id="btn-copy">Copy JSON</button>
  <button type="button" id="btn-export">Export JSON</button>
</nav>
<div class="toast" id="toast"></div>
<script>
const ITEMS = {serialized_items};
const STORAGE_KEY = "vote_ballot_phase4b_rebuild";
let currentIndex = 0;
let votes = {{}};
try {{
  votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}") || {{}};
}} catch (_error) {{
  votes = {{}};
}}

function notify(text) {{
  const toast = document.getElementById("toast");
  toast.textContent = text;
  toast.classList.add("visible");
  setTimeout(() => toast.classList.remove("visible"), 1500);
}}

function buildExportPayload() {{
  return JSON.stringify({{
    ballot: "primary",
    voted_count: Object.keys(votes).length,
    total_pairs: ITEMS.length,
    votes: votes,
    exported_at: new Date().toISOString()
  }}, null, 2);
}}

function render() {{
  const item = ITEMS[currentIndex];
  const currentVote = votes[item.id] || "";
  document.getElementById("ref-title").textContent = "[" + (currentIndex + 1) + "/" + ITEMS.length + "] Target Reference: " + item.label;
  document.getElementById("ref-domain").textContent = item.domain;
  document.getElementById("img-ref").src = item.ref_image;
  document.getElementById("img-left").src = item.left_image;
  document.getElementById("img-right").src = item.right_image;

  document.getElementById("pane-left").dataset.selected = String(currentVote === "left");
  document.getElementById("pane-right").dataset.selected = String(currentVote === "right");
  document.getElementById("status-left").textContent = currentVote === "left" ? "PICKED" : (currentVote === "tie" ? "TIE" : "");
  document.getElementById("status-right").textContent = currentVote === "right" ? "PICKED" : (currentVote === "tie" ? "TIE" : "");
  document.getElementById("btn-left").dataset.active = String(currentVote === "left");
  document.getElementById("btn-tie").dataset.active = String(currentVote === "tie");
  document.getElementById("btn-right").dataset.active = String(currentVote === "right");
  document.getElementById("progress-label").textContent = Object.keys(votes).length + " / " + ITEMS.length + " voted";
}}

function castVote(choice) {{
  const item = ITEMS[currentIndex];
  votes[item.id] = choice;
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(votes)); }} catch (_error) {{}}
  render();
  if (currentIndex < ITEMS.length - 1) {{
    setTimeout(() => {{
      currentIndex += 1;
      render();
    }}, 160);
  }}
}}

document.getElementById("btn-prev").addEventListener("click", () => {{
  currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length;
  render();
}});
document.getElementById("btn-next").addEventListener("click", () => {{
  currentIndex = (currentIndex + 1) % ITEMS.length;
  render();
}});
document.getElementById("btn-left").addEventListener("click", () => castVote("left"));
document.getElementById("btn-tie").addEventListener("click", () => castVote("tie"));
document.getElementById("btn-right").addEventListener("click", () => castVote("right"));
document.getElementById("btn-copy").addEventListener("click", async () => {{
  const payload = buildExportPayload();
  try {{
    await navigator.clipboard.writeText(payload);
    notify("Copied votes JSON");
  }} catch (_error) {{
    window.prompt("Copy votes JSON:", payload);
  }}
}});
document.getElementById("btn-export").addEventListener("click", () => {{
  const blob = new Blob([buildExportPayload()], {{ type: "application/json" }});
  const downloadLink = document.createElement("a");
  downloadLink.href = URL.createObjectURL(blob);
  downloadLink.download = "votes_phase4b_rebuild.json";
  downloadLink.click();
  URL.revokeObjectURL(downloadLink.href);
  notify("Exported votes JSON");
}});

window.addEventListener("keydown", (event) => {{
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if (key === "1") castVote("left");
  else if (key === "2") castVote("right");
  else if (key === "t") castVote("tie");
  else if (key === "arrowleft") {{
    currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length;
    render();
  }} else if (key === "arrowright") {{
    currentIndex = (currentIndex + 1) % ITEMS.length;
    render();
  }}
}});

render();
</script>
</body>
</html>
"""


def _render_three_panel_pngs(ballot_items: list[dict[str, str]]) -> None:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    ref_width, ref_height = 870, 489
    cand_width, cand_height = 870, 544
    gap, padding, top_header, row_header = 20, 24, 38, 34
    canvas_width = padding * 2 + cand_width * 2 + gap
    canvas_height = top_header + ref_height + gap + row_header + cand_height + padding
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    total_sites = len(ballot_items)
    for pair_number, item in enumerate(ballot_items, start=1):
        canvas = Image.new("RGB", (canvas_width, canvas_height), (17, 17, 20))
        drawer = ImageDraw.Draw(canvas)

        ref_x = (canvas_width - ref_width) // 2
        drawer.text(
            (ref_x, 10),
            f"[{pair_number}/{total_sites}] Target Reference: {item['label']} ({item['domain']})",
            fill=(244, 244, 245),
            font=font,
        )
        ref_source = WORK_ROOT / item["ref_image"].lstrip("./")
        with Image.open(ref_source) as opened_ref:
            ref_rgb = opened_ref.convert("RGB").resize((ref_width, ref_height), Image.Resampling.LANCZOS)
        canvas.paste(ref_rgb, (ref_x, top_header))
        drawer.rectangle([ref_x, top_header, ref_x + ref_width - 1, top_header + ref_height - 1], outline=(92, 92, 102), width=1)

        label_y = top_header + ref_height + gap
        image_y = label_y + row_header
        drawer.text((padding, label_y + 6), f"[{pair_number}/{total_sites}] Option 1 (Left)", fill=(244, 244, 245), font=font)
        drawer.text((padding + cand_width + gap, label_y + 6), f"[{pair_number}/{total_sites}] Option 2 (Right)", fill=(244, 244, 245), font=font)

        for column_offset, rel_path in ((0, item["left_image"]), (cand_width + gap, item["right_image"])):
            source_path = WORK_ROOT / rel_path.lstrip("./")
            with Image.open(source_path) as opened_cand:
                rgb_cand = opened_cand.convert("RGB")
                crop_height = int(rgb_cand.width * (cand_height / cand_width))
                if rgb_cand.height > crop_height:
                    rgb_cand = rgb_cand.crop((0, 0, rgb_cand.width, crop_height))
                resized = rgb_cand.resize((cand_width, cand_height), Image.Resampling.LANCZOS)
            canvas.paste(resized, (padding + column_offset, image_y))
            drawer.rectangle(
                [padding + column_offset, image_y, padding + column_offset + cand_width - 1, image_y + cand_height - 1],
                outline=(63, 63, 70),
                width=1,
            )

        out_path = ARTIFACT_ROOT / f"rebuild_pair_{pair_number:02d}.png"
        canvas.save(out_path, format="PNG")


def _build_blind_ballot(
    winners_by_site: dict[str, dict[str, dict[str, object]]],
    active_sites: list[dict[str, str]],
) -> None:
    if BALLOT_PRIMARY_ROOT.exists():
        shutil.rmtree(BALLOT_PRIMARY_ROOT)
    BALLOT_PRIMARY_ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202)
    ballot_items: list[dict[str, str]] = []
    answer_key: dict[str, dict[str, dict[str, str]]] = {"primary": {}}

    for site_spec in active_sites:
        site_id = site_spec["id"]
        short_id = site_spec["short_id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        shutil.copy2(ref_png, BALLOT_PRIMARY_ROOT / f"{short_id}_ref.png")

        arm_pair = [
            ("helium_craft_bon4", str(winners_by_site[site_id]["helium_craft_bon4"]["winner_png_path"])),
            ("helium_planish_ref", str(winners_by_site[site_id]["helium_planish_ref"]["winner_png_path"])),
        ]
        if rng.random() < 0.5:
            left_entry, right_entry = arm_pair[0], arm_pair[1]
        else:
            left_entry, right_entry = arm_pair[1], arm_pair[0]

        shutil.copy2(left_entry[1], BALLOT_PRIMARY_ROOT / f"{short_id}_left.png")
        shutil.copy2(right_entry[1], BALLOT_PRIMARY_ROOT / f"{short_id}_right.png")

        ballot_items.append(
            {
                "id": site_id,
                "label": site_spec["label"],
                "domain": site_spec["domain"],
                "ref_image": f"./ballot_primary/{short_id}_ref.png",
                "left_image": f"./ballot_primary/{short_id}_left.png",
                "right_image": f"./ballot_primary/{short_id}_right.png",
            }
        )
        answer_key["primary"][site_id] = {"left": left_entry[0], "right": right_entry[0]}

    ballot_html = _render_ballot_html(
        title="Blind Frontier Website Rebuild Review (Phase 4B)",
        subtitle=(
            "Target reference website on top. Below are two independent brand-neutral rebuilds "
            "generated by the same model. Left and Right positions are randomized. Pick which "
            "side captures the target aesthetic craft, hierarchy, and restraint better."
        ),
        items=ballot_items,
    )
    (WORK_ROOT / "review.html").write_text(ballot_html, encoding="utf-8")
    ANSWER_KEY_PATH.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    _render_three_panel_pngs(ballot_items)


def _score_exported_votes(votes_path: Path) -> None:
    if not ANSWER_KEY_PATH.is_file():
        raise FileNotFoundError(f"Answer key not found: {ANSWER_KEY_PATH}")
    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))["primary"]
    votes_payload = json.loads(votes_path.read_text(encoding="utf-8"))
    votes = dict(votes_payload.get("votes", {}))

    wins_planish = 0
    wins_opponent = 0
    ties = 0
    details: list[dict[str, str]] = []
    for site_id, sides in answer_key.items():
        choice = str(votes.get(site_id, "")).lower()
        if choice == "tie":
            winner_arm = "tie"
            ties += 1
        elif choice in ("left", "right"):
            winner_arm = str(sides[choice])
            if winner_arm == "helium_planish_ref":
                wins_planish += 1
            else:
                wins_opponent += 1
        else:
            continue
        details.append({"site_id": site_id, "vote": choice, "winner": winner_arm})

    decisive = wins_planish + wins_opponent
    binomial_p = float(stats.binomtest(wins_planish, decisive, 0.5).pvalue) if decisive > 0 else 1.0
    print(
        json.dumps(
            {
                "opponent": "helium_craft_bon4",
                "voted_sites": len(details),
                "wins_helium_planish_ref": wins_planish,
                "wins_helium_craft_bon4": wins_opponent,
                "ties": ties,
                "decisive_win_rate_planish": round((wins_planish / decisive) if decisive > 0 else 0.0, 4),
                "two_sided_binomial_p": round(binomial_p, 6),
                "details": details,
            },
            indent=2,
        )
    )


def _run_benchmark(selected_site_ids: list[str] | None) -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required in environment.")
    loupe_command = _resolve_loupe_command()

    active_sites = [
        site_spec
        for site_spec in SITES
        if selected_site_ids is None or site_spec["id"] in selected_site_ids
    ]
    if not active_sites:
        raise ValueError("No matching sites selected.")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    m_canon_by_id = {str(entry["id"]): entry for entry in load_m_canon()}
    catalog_by_id = {str(item["id"]): item for item in load_catalog()}
    exemplar_embeddings = load_exemplar_embeddings()

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load checkpoints.")

    # Step 1: Programmatically extract visual profile + reference vectors from M_canon proofs.
    profiles: dict[str, dict[str, object]] = {}
    ref_vectors: dict[str, dict[str, np.ndarray]] = {}
    for site_spec in active_sites:
        site_id = site_spec["id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        if not ref_png.is_file():
            raise FileNotFoundError(f"Missing M_canon reference PNG: {ref_png}")
        canon_entry = m_canon_by_id[site_id]
        profile = _extract_reference_visual_profile(ref_png, canon_entry, catalog_by_id, exemplar_embeddings)
        profiles[site_id] = profile
        ref_siglip_raw, ref_dino_raw = _extract_raw_backbone_pair(scorer, ref_png)
        ref_taste = np.asarray(canon_entry["taste_embedding"], dtype=np.float64)
        ref_taste = ref_taste / max(float(np.linalg.norm(ref_taste)), 1e-8)
        ref_style = np.asarray(canon_entry["style_embedding"], dtype=np.float64)
        ref_style = ref_style / max(float(np.linalg.norm(ref_style)), 1e-8)
        ref_vectors[site_id] = {
            "taste": ref_taste,
            "style": ref_style,
            "palette": np.asarray(profile["palette_moments_vec"], dtype=np.float64),
            "siglip_raw": ref_siglip_raw,
            "dino_raw": ref_dino_raw,
        }
        print(
            f"[phase4b] profile {site_id:20s}: polarity={profile['polarity']:5s} "
            f"ground={profile['ground_hex']} surface={profile['surface_hex']} accent={profile['accent_hex']} "
            f"ws={profile['whitespace_ratio']:.2f} sym={profile['symmetry_score']:.2f} ex={profile['nearest_exemplar_id']}",
            flush=True,
        )

    # Step 2: Generate A1/A2 (neutral N=4) and B R1 (planish telemetry N=4).
    usage_records: list[dict[str, object]] = []
    generation_jobs: list[tuple[str, str, str, Path, Path, float]] = []
    prompt_lookup: dict[tuple[str, str], str] = {}
    for site_spec in active_sites:
        site_id = site_spec["id"]
        prompt_lookup[(site_id, "neutral")] = _build_neutral_prompt(site_spec)
        prompt_lookup[(site_id, "planish")] = _build_planish_ref_prompt(site_spec, profiles[site_id])
        for sample_index in range(CANDIDATE_COUNT):
            generation_jobs.append(
                (
                    site_id,
                    "neutral",
                    f"k{sample_index}",
                    PAGES_ROOT / site_id / f"neutral_k{sample_index}.html",
                    USAGE_ROOT / site_id / f"neutral_k{sample_index}.json",
                    CANDIDATE_TEMPERATURE,
                )
            )
            generation_jobs.append(
                (
                    site_id,
                    "planish",
                    f"r1_k{sample_index}",
                    PAGES_ROOT / site_id / f"planish_r1_k{sample_index}.html",
                    USAGE_ROOT / site_id / f"planish_r1_k{sample_index}.json",
                    CANDIDATE_TEMPERATURE,
                )
            )

    print(f"[phase4b] Generating up to {len(generation_jobs)} round-1 HTML pages via {GEMINI_MODEL} ({THINKING_LEVEL})...", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(
                _generate_cached_html,
                prompt_text=prompt_lookup[(site_id, arm_label)],
                html_out_path=html_path,
                usage_out_path=usage_path,
                temperature=temperature,
                api_key=api_key,
            ): (site_id, arm_label, tag)
            for site_id, arm_label, tag, html_path, usage_path, temperature in generation_jobs
        }
        for future in as_completed(future_map):
            site_id, arm_label, tag = future_map[future]
            usage_record = future.result()
            usage_record["site_id"] = site_id
            usage_record["arm"] = arm_label
            usage_record["tag"] = tag
            usage_records.append(usage_record)
            print(
                f"  gen {site_id} {arm_label}/{tag}: {usage_record['bytes']} B, "
                f"in={usage_record['prompt_tokens']} out={usage_record['completion_tokens']} thoughts={usage_record['thoughts_tokens']}",
                flush=True,
            )

    # Step 3: Render & score all round-1 candidates against target reference.
    neutral_candidates: dict[str, list[dict[str, object]]] = {}
    planish_candidates: dict[str, list[dict[str, object]]] = {}
    refine_triggers: dict[str, dict[str, object]] = {}

    for site_spec in active_sites:
        site_id = site_spec["id"]
        vectors = ref_vectors[site_id]
        neutral_list: list[dict[str, object]] = []
        planish_list: list[dict[str, object]] = []
        for sample_index in range(CANDIDATE_COUNT):
            for arm_label, target_list, filename_prefix in (
                ("neutral", neutral_list, f"neutral_k{sample_index}"),
                ("planish", planish_list, f"planish_r1_k{sample_index}"),
            ):
                html_path = PAGES_ROOT / site_id / f"{filename_prefix}.html"
                proof_folder = PROOFS_ROOT / site_id / filename_prefix
                loupe_report = _capture_loupe_vdet_and_png(html_path, proof_folder, loupe_command)
                png_path = Path(str(loupe_report["png_path"]))
                metrics = _score_against_reference(
                    scorer,
                    png_path,
                    html_path,
                    loupe_report["craft"],
                    vectors["taste"],
                    vectors["style"],
                    vectors["palette"],
                    vectors["siglip_raw"],
                    vectors["dino_raw"],
                )
                target_list.append(
                    {
                        "sample_index": sample_index,
                        "tag": filename_prefix.replace("planish_", ""),
                        "html_path": str(html_path),
                        "png_path": str(png_path),
                        "rgb_std": loupe_report["rgb_std"],
                        "is_blank": loupe_report["is_blank"],
                        "metrics": metrics,
                    }
                )
        neutral_candidates[site_id] = neutral_list
        planish_candidates[site_id] = planish_list
        r1_best = max(planish_list, key=lambda item: _craft_first_sort_key(item["metrics"]))
        r1_findings = int(r1_best["metrics"]["n_findings"])
        should_refine = r1_findings > 0
        refine_triggers[site_id] = {
            "triggered": should_refine,
            "r1_best_tag": str(r1_best["tag"]),
            "r1_best_findings": r1_findings,
            "r1_best_v_det": float(r1_best["metrics"]["v_det"]),
            "r1_best_ref_align": float(r1_best["metrics"]["ref_align_score"]),
            "accepted": False,
        }
        print(
            f"  scored {site_id}: neutral_raw={[round(x['metrics']['raw_combined_cos_to_ref'], 3) for x in neutral_list]} "
            f"| planish_align={[round(x['metrics']['ref_align_score'], 3) for x in planish_list]} "
            f"| refine_gate={should_refine} (f={r1_findings})",
            flush=True,
        )

    # Step 4: Craft-only gated refine pass (ONLY if n_findings > 0).
    refine_jobs: list[tuple[str, str, Path, Path]] = []
    for site_spec in active_sites:
        site_id = site_spec["id"]
        if not bool(refine_triggers[site_id]["triggered"]):
            continue
        r1_best = max(planish_candidates[site_id], key=lambda item: _craft_first_sort_key(item["metrics"]))
        draft_html = Path(str(r1_best["html_path"])).read_text(encoding="utf-8", errors="replace")
        refine_prompt = _build_craft_refine_prompt(site_spec, profiles[site_id], draft_html, r1_best["metrics"])
        refine_jobs.append(
            (
                site_id,
                refine_prompt,
                PAGES_ROOT / site_id / "planish_r2_refined.html",
                USAGE_ROOT / site_id / "planish_r2_refined.json",
            )
        )

    if refine_jobs:
        print(f"[phase4b] Running {len(refine_jobs)} craft-only refine pass(es)...", flush=True)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            refine_futures = {
                executor.submit(
                    _generate_cached_html,
                    prompt_text=refine_prompt,
                    html_out_path=html_path,
                    usage_out_path=usage_path,
                    temperature=REFINE_TEMPERATURE,
                    api_key=api_key,
                ): site_id
                for site_id, refine_prompt, html_path, usage_path in refine_jobs
            }
            for future in as_completed(refine_futures):
                site_id = refine_futures[future]
                usage_record = future.result()
                usage_record["site_id"] = site_id
                usage_record["arm"] = "planish"
                usage_record["tag"] = "r2_refined"
                usage_records.append(usage_record)
                print(
                    f"  refine {site_id}: {usage_record['bytes']} B, "
                    f"in={usage_record['prompt_tokens']} out={usage_record['completion_tokens']} thoughts={usage_record['thoughts_tokens']}",
                    flush=True,
                )
    else:
        print("[phase4b] Craft-only refine skipped on all sites (all winners have 0 findings).", flush=True)

    # Step 5: Select winners, copy persistent proofs, aggregate metrics.
    winners_by_site: dict[str, dict[str, dict[str, object]]] = {}
    blank_count = 0
    device_seen = ""
    human_taste_flags: list[bool] = []

    for site_spec in active_sites:
        site_id = site_spec["id"]
        vectors = ref_vectors[site_id]
        r1_best = max(planish_candidates[site_id], key=lambda item: _craft_first_sort_key(item["metrics"]))
        winner_b = r1_best
        if bool(refine_triggers[site_id]["triggered"]):
            r2_html = PAGES_ROOT / site_id / "planish_r2_refined.html"
            r2_loupe = _capture_loupe_vdet_and_png(r2_html, PROOFS_ROOT / site_id / "planish_r2_refined", loupe_command)
            r2_png = Path(str(r2_loupe["png_path"]))
            r2_metrics = _score_against_reference(
                scorer,
                r2_png,
                r2_html,
                r2_loupe["craft"],
                vectors["taste"],
                vectors["style"],
                vectors["palette"],
                vectors["siglip_raw"],
                vectors["dino_raw"],
            )
            r1_m = r1_best["metrics"]
            improved_craft = (
                int(r2_metrics["n_findings"]) < int(r1_m["n_findings"])
                or float(r2_metrics["v_det"]) > float(r1_m["v_det"]) + 1e-6
            )
            kept_ref = float(r2_metrics["ref_align_score"]) >= float(r1_m["ref_align_score"]) - 0.08
            if improved_craft and kept_ref:
                winner_b = {
                    "tag": "r2_refined",
                    "html_path": str(r2_html),
                    "png_path": str(r2_png),
                    "rgb_std": r2_loupe["rgb_std"],
                    "is_blank": r2_loupe["is_blank"],
                    "metrics": r2_metrics,
                }
                refine_triggers[site_id]["accepted"] = True

        winner_a1 = neutral_candidates[site_id][0]
        winner_a2 = max(neutral_candidates[site_id], key=lambda item: _vdet_sort_key(item["metrics"]))

        site_winners: dict[str, dict[str, object]] = {}
        for arm_name, chosen in (
            ("helium_1shot", winner_a1),
            ("helium_craft_bon4", winner_a2),
            ("helium_planish_ref", winner_b),
        ):
            persist_folder = WINNER_PROOFS_ROOT / site_id / arm_name
            persist_folder.mkdir(parents=True, exist_ok=True)
            persist_png = persist_folder / "desktop-light.png"
            shutil.copy2(str(chosen["png_path"]), persist_png)
            if bool(chosen["is_blank"]):
                blank_count += 1
            metrics = dict(chosen["metrics"])
            device_seen = str(metrics["device"])
            human_taste_flags.append(bool(metrics["human_taste_loaded"]))
            site_winners[arm_name] = {
                "selected_tag": str(chosen["tag"]),
                "winner_png_path": str(persist_png),
                "rgb_std": chosen["rgb_std"],
                "is_blank": chosen["is_blank"],
                **metrics,
            }
        winners_by_site[site_id] = site_winners

    total_prompt = sum(int(record["prompt_tokens"]) for record in usage_records)
    total_completion = sum(int(record["completion_tokens"]) for record in usage_records)
    total_thoughts = sum(int(record.get("thoughts_tokens", 0)) for record in usage_records)

    arm_summaries: dict[str, dict[str, object]] = {}
    for arm_name in ("helium_1shot", "helium_craft_bon4", "helium_planish_ref"):
        rows = [winners_by_site[site_spec["id"]][arm_name] for site_spec in active_sites]
        arm_summaries[arm_name] = {
            "count": len(rows),
            "loupe_pass_rate": round(sum(1 for row in rows if row["passed_loupe"]) / len(rows), 4),
            "mean_v_det": round(float(np.mean([row["v_det"] for row in rows])), 4),
            "mean_n_findings": round(float(np.mean([row["n_findings"] for row in rows])), 4),
            "mean_raw_siglip_cos": round(float(np.mean([row["raw_siglip_cos_to_ref"] for row in rows])), 4),
            "mean_raw_dinov2_cos": round(float(np.mean([row["raw_dinov2_wire_cos_to_ref"] for row in rows])), 4),
            "mean_raw_combined_cos": round(float(np.mean([row["raw_combined_cos_to_ref"] for row in rows])), 4),
            "mean_palette_l1_to_ref": round(float(np.mean([row["palette_l1_to_ref"] for row in rows])), 4),
            "mean_taste_sim_in_loop": round(float(np.mean([row["taste_sim"] for row in rows])), 4),
            "mean_style_sim_in_loop": round(float(np.mean([row["style_sim"] for row in rows])), 4),
            "mean_ref_align_in_loop": round(float(np.mean([row["ref_align_score"] for row in rows])), 4),
        }

    if selected_site_ids is None:
        _build_blind_ballot(winners_by_site, active_sites)

    public_profiles = {
        site_id: {
            key: value
            for key, value in profile.items()
            if key != "palette_moments_vec"
        }
        for site_id, profile in profiles.items()
    }
    public_sites = {
        site_id: {
            arm_name: {
                key: value
                for key, value in row.items()
                if key != "winner_png_path"
            }
            for arm_name, row in site_map.items()
        }
        for site_id, site_map in winners_by_site.items()
    }

    scorecard = {
        "benchmark": "phase4b_frontier_rebuild",
        "generator_model": GEMINI_MODEL,
        "thinking_level": THINKING_LEVEL,
        "google_fonts_unlocked": True,
        "loupe_wait_ms": LOUPE_WAIT_MS,
        "sites_count": len(active_sites),
        "candidates_per_arm": CANDIDATE_COUNT,
        "device": device_seen,
        "human_taste_loaded_all": bool(all(human_taste_flags)) if human_taste_flags else False,
        "blank_winner_renders": blank_count,
        "refine_gate": {
            "rule": "n_findings > 0; accept iff craft improves AND ref_align drop <= 0.08",
            "triggered_count": sum(1 for item in refine_triggers.values() if bool(item["triggered"])),
            "accepted_count": sum(1 for item in refine_triggers.values() if bool(item["accepted"])),
            "per_site": refine_triggers,
        },
        "usage": {
            "total_calls": len(usage_records),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "thoughts_tokens": total_thoughts,
            "total_tokens": total_prompt + total_completion + total_thoughts,
        },
        "extracted_profiles": public_profiles,
        "arm_summaries": arm_summaries,
        "per_site": public_sites,
        "blind_ballot": {
            "primary_relative_path": "data/phase4b_frontier_rebuild/review.html",
            "human_votes_status": "pending",
        },
    }

    if selected_site_ids is None:
        SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n[phase4b] SUMMARY:", flush=True)
    print(
        f"  device={device_seen} human_taste_loaded_all={scorecard['human_taste_loaded_all']} "
        f"blank_winners={blank_count} refine_triggered={scorecard['refine_gate']['triggered_count']}/{len(active_sites)} "
        f"accepted={scorecard['refine_gate']['accepted_count']}/{len(active_sites)}",
        flush=True,
    )
    print(
        f"  tokens: calls={len(usage_records)} in={total_prompt} out={total_completion} "
        f"thoughts={total_thoughts} total={total_prompt + total_completion + total_thoughts}",
        flush=True,
    )
    for arm_name, summary in arm_summaries.items():
        print(
            f"  {arm_name:18s} | pass={summary['loupe_pass_rate']:.2f} v_det={summary['mean_v_det']:.3f} "
            f"f={summary['mean_n_findings']:.2f} raw_sig={summary['mean_raw_siglip_cos']:.3f} "
            f"raw_dino={summary['mean_raw_dinov2_cos']:.3f} raw_avg={summary['mean_raw_combined_cos']:.3f} "
            f"pal_l1={summary['mean_palette_l1_to_ref']:.3f} ref_align={summary['mean_ref_align_in_loop']:.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4B frontier website rebuild blind A/B benchmark.")
    parser.add_argument("--sites", nargs="+", default=None, help="Optional subset of site IDs.")
    parser.add_argument("--score-votes", type=Path, default=None, help="Score exported blind votes JSON.")
    arguments = parser.parse_args()
    if arguments.score_votes is not None:
        _score_exported_votes(arguments.score_votes)
        return
    _run_benchmark(arguments.sites)


if __name__ == "__main__":
    main()
