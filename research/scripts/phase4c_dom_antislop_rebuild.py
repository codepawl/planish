"""Phase 4C: Real DOM Computed-Style + Hard Anti-Slop Frontier Rebuild Benchmark.

Fixes all three concrete defects discovered in Phase 4B:
1. Accurate font classification (strips `sans-serif` before checking `serif`,
   using live computed DOM `fontFamily`, size, weight, and letter-spacing).
2. Hybrid DOM + pixel-border ground fusion: uses real DOM `getComputedStyle`
   colors/typography/word-count, falling back automatically to `M_canon` border
   pixel ground polarity ONLY when `contrast(dom_ground, dom_ink) < 3.0` (e.g.,
   transparent `body` backgrounds).
3. Hard deterministic anti-slop enforcement via `planish.anti_slop.audit_ui_slop`:
   zero eyebrow/kicker labels above headlines, zero decorative pills/chips/
   pulsing dots, concise copy budget derived from `fold_word_count`, and zero
   AI buzzwords.

Reuses Phase 4B's cached Arm A neutral pages (`neutral_k0..3`) for zero wasted
API calls and exact apples-to-apples comparison on `gemini-4-helium`.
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

from planish.anti_slop import audit_ui_slop
from planish.calibration import load_m_canon
from planish.inference import get_ui_scorer
from planish.ui_features import compute_loupe_vdet, extract_palette_moments, make_wireframe_view

M_CANON_PROOFS_ROOT = REPO_ROOT / "data" / "m_canon" / "proofs"
PHASE4B_ROOT = REPO_ROOT / "data" / "phase4b_frontier_rebuild"
PHASE4B_PAGES_ROOT = PHASE4B_ROOT / "pages"
PHASE4B_PROOFS_ROOT = PHASE4B_ROOT / "proofs"

WORK_ROOT = REPO_ROOT / "data" / "phase4c_dom_rebuild"
DOM_PROFILES_PATH = WORK_ROOT / "dom_profiles.json"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
WINNER_PROOFS_ROOT = WORK_ROOT / "winner_proofs"
BALLOT_PRIMARY_ROOT = WORK_ROOT / "ballot_primary"
ANSWER_KEY_PATH = WORK_ROOT / "answer_key.json"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase4c_dom_rebuild.json"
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
REFINE_TEMPERATURE = 0.35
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


def _hex_to_rgb(hex_value: str) -> tuple[int, int, int]:
    cleaned = hex_value.strip().lstrip("#")
    if len(cleaned) != 6:
        return (128, 128, 128)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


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


def _contrast_ratio(first_hex: str, second_hex: str) -> float:
    lum_first = _relative_luminance(_hex_to_rgb(first_hex))
    lum_second = _relative_luminance(_hex_to_rgb(second_hex))
    return (max(lum_first, lum_second) + 0.05) / (min(lum_first, lum_second) + 0.05)


def _pixel_border_ground_and_surface(png_path: Path) -> tuple[str, str, str]:
    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").resize((320, 180), Image.Resampling.BILINEAR)
    small_rgb = np.asarray(rgb_image, dtype=np.uint8)
    height, width, _ = small_rgb.shape
    border_mask = np.zeros((height, width), dtype=bool)
    margin_y = max(1, int(height * 0.12))
    margin_x = max(1, int(width * 0.12))
    border_mask[:margin_y, :] = True
    border_mask[-margin_y:, :] = True
    border_mask[:, :margin_x] = True
    border_mask[:, -margin_x:] = True
    border_quantized = (small_rgb[border_mask] // 8) * 8
    unique_colors, color_counts = np.unique(border_quantized, axis=0, return_counts=True)
    ground_rgb = tuple(int(channel) for channel in unique_colors[int(np.argmax(color_counts))])
    polarity = "dark" if _relative_luminance(ground_rgb) < 0.35 else "light"
    shift = 16 if polarity == "dark" else -12
    surface_rgb = tuple(max(0, min(255, channel + shift)) for channel in ground_rgb)
    return _rgb_to_hex(ground_rgb), _rgb_to_hex(surface_rgb), polarity


def _fuse_dom_and_pixel_profile(dom_entry: dict[str, object], ref_png: Path) -> dict[str, object]:
    ground_hex = str(dom_entry["ground_hex"])
    surface_hex = str(dom_entry["surface_hex"])
    ink_hex = str(dom_entry["ink_hex"])
    border_hex = str(dom_entry["border_hex"])
    accent_hex = str(dom_entry["accent_hex"])
    polarity = str(dom_entry["polarity"])
    ground_source = "dom_computed"

    if _contrast_ratio(ground_hex, ink_hex) < 3.0:
        ground_hex, surface_hex, polarity = _pixel_border_ground_and_surface(ref_png)
        ground_source = "pixel_border_fallback"
        if _contrast_ratio(ground_hex, ink_hex) < 4.5:
            ink_hex = "#f4f4f5" if polarity == "dark" else "#111114"
        border_hex = "#26262c" if polarity == "dark" else "#d4d4d8"
    if _contrast_ratio(ground_hex, accent_hex) < 1.5:
        accent_hex = ink_hex

    # Guard against transparent/identical borders or harsh fallback accent colors.
    if border_hex.lower() == ground_hex.lower():
        border_hex = "#26262c" if polarity == "dark" else "#e4e4e7"

    fold_words = int(dom_entry.get("fold_word_count", 160))
    target_word_budget = max(140, min(320, fold_words + 60))

    return {
        "polarity": polarity,
        "ground_hex": ground_hex,
        "surface_hex": surface_hex,
        "border_hex": border_hex,
        "ink_hex": ink_hex,
        "accent_hex": accent_hex,
        "accent_mode": str(dom_entry["accent_mode"]),
        "button_radius": str(dom_entry["button_radius"]),
        "font_voice": str(dom_entry["font_voice"]),
        "google_font_suggestion": str(dom_entry["google_font_suggestion"]),
        "h1_font_size": str(dom_entry["h1_font_size"]),
        "h1_font_weight": str(dom_entry["h1_font_weight"]),
        "h1_letter_spacing": str(dom_entry["h1_letter_spacing"]),
        "ref_fold_words": fold_words,
        "target_word_budget": target_word_budget,
        "ground_source": ground_source,
    }


def _format_dom_antislop_brief(profile: dict[str, object]) -> str:
    return "\n".join(
        [
            "MEASURED REFERENCE DESIGN TOKENS (extracted from live computed DOM + reference canvas):",
            f"- Surface polarity: {profile['polarity']} (source: {profile['ground_source']})",
            f"- Background: {profile['ground_hex']} | Secondary surface: {profile['surface_hex']} | Hairline border: {profile['border_hex']}",
            f"- Primary ink: {profile['ink_hex']} | Primary accent: {profile['accent_hex']} ({profile['accent_mode']})",
            f"- Typography voice: {profile['font_voice']} (load Google Font '{profile['google_font_suggestion']}' + clean fallback)",
            f"- Heading scale: h1 font-size ~{profile['h1_font_size']}, weight {profile['h1_font_weight']}, letter-spacing {profile['h1_letter_spacing']}, button radius {profile['button_radius']}",
            "STRICT ANTI-SLOP & CONCISENESS RULES:",
            "- ZERO eyebrow or kicker labels above headings (no uppercase micro-labels, no '01 //', no 'NEW / BETA' tags).",
            "- ZERO decorative pill badges, status chips, or pulsing/blinking dots anywhere on the page.",
            f"- Terse, confident copy: keep total visible body words <= {profile['target_word_budget']} words (short headline, 1-sentence subtitle, concise labels, zero marketing filler).",
            "- Ban AI buzzwords (seamless, elevate, supercharge, unleash, empower, reimagined, game-changer, cutting-edge, effortlessly, next-generation, delve, tapestry).",
            "- Ban heavy drop shadows, glassmorphism, and glowing gradients; separate structure with whitespace rhythm and hairline borders only.",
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
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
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
            raw_text = "".join(str(part.get("text", "")) for part in parts if not part.get("thought", False))
            usage = parsed.get("usageMetadata", {})
            return raw_text, {
                "model": GEMINI_MODEL,
                "thinking_level": THINKING_LEVEL,
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
                "total_tokens": int(usage.get("totalTokenCount", 0)),
                "finish_reason": finish_reason,
                "temperature": temperature,
            }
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

    if usage_record["finish_reason"] == "MAX_TOKENS" or "</html>" not in cleaned_html.lower():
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


def _score_candidate(
    scorer: object,
    png_path: Path,
    html_path: Path,
    loupe_craft: dict[str, object],
    target_word_budget: int,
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

    html_raw = html_path.read_text(encoding="utf-8", errors="replace")
    anti_slop = audit_ui_slop(html_raw, max_words=target_word_budget, max_eyebrows=0, max_chips=1)
    anti_slop_counts = dict(anti_slop["counts"])

    return {
        "v_det": round(float(loupe_craft["v_det"]), 4),
        "n_findings": int(loupe_craft["n_findings"]),
        "n_warnings": int(loupe_craft["n_warnings"]),
        "hard_fail": bool(loupe_craft["hard_fail"]),
        "passed_loupe": bool(loupe_craft["passed"]),
        "finding_counts": dict(loupe_craft["finding_counts"]),
        "human_taste_loaded": bool(neural.get("human_taste_loaded", False)),
        "device": str(neural["device"]),
        "taste_sim": round(taste_sim, 4),
        "style_sim": round(style_sim, 4),
        "palette_l1_to_ref": round(palette_l1, 4),
        "ref_align_score": round(ref_align_score, 4),
        "raw_siglip_cos_to_ref": round(raw_siglip_cos, 4),
        "raw_dinov2_wire_cos_to_ref": round(raw_dino_cos, 4),
        "raw_combined_cos_to_ref": round(raw_combined_cos, 4),
        "ui_slop_penalty": float(anti_slop["ui_slop_penalty"]),
        "word_count": int(anti_slop_counts["word_count"]),
        "eyebrow_count": int(anti_slop_counts["eyebrow_count"]),
        "chip_count": int(anti_slop_counts["chip_count"]),
        "pulse_dot_count": int(anti_slop_counts["pulse_dot_count"]),
        "text_slop_score": float(anti_slop["text_audit"]["text_slop_score"]),
        "anti_slop_repairs": list(anti_slop["repairs"]),
    }


def _selection_sort_key(metrics: dict[str, object]) -> tuple[int, int, float, float]:
    return (
        int(bool(metrics["passed_loupe"])),
        -int(bool(metrics["hard_fail"])),
        round(
            float(metrics["ref_align_score"])
            - 0.35 * float(metrics["ui_slop_penalty"])
            + 0.15 * float(metrics["v_det"]),
            6,
        ),
        float(metrics["v_det"]),
    )


def _vdet_sort_key(metrics: dict[str, object]) -> tuple[float, int]:
    return (float(metrics["v_det"]), -int(metrics["n_findings"]))


def _build_surgical_refine_prompt(
    site_spec: dict[str, str],
    profile: dict[str, object],
    draft_html: str,
    metrics: dict[str, object],
) -> str:
    repairs = [
        f"- Fix {count} `{kind}` finding(s) from Chromium layout/contrast audit."
        for kind, count in dict(metrics["finding_counts"]).items()
    ]
    repairs.extend(f"- {item}" for item in list(metrics["anti_slop_repairs"]))
    return "\n\n".join(
        [
            site_spec["brief"],
            _format_dom_antislop_brief(profile),
            "SURGICAL REPAIR PASS:\n"
            + "\n".join(repairs)
            + "\nPreserve the layout hierarchy, palette, and font choices. Only apply the surgical fixes listed above.",
            "EXISTING HTML DRAFT:\n```html\n" + draft_html + "\n```",
            SHARED_HTML_CONSTRAINT,
        ]
    )


def _render_ballot_html(*, title: str, subtitle: str, items: list[dict[str, str]]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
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
    margin: 0 auto 18px;
    max-width: 920px;
  }}
  .ref-head, .pane-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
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
  <div class="hint">Keys: 1 Left better | 2 Right better | T Tie | Left/Right arrows Navigate</div>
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
  <button type="button" id="btn-export">Export JSON</button>
</nav>
<script>
const ITEMS = {serialized_items};
const STORAGE_KEY = "vote_ballot_phase4c_dom_rebuild";
let currentIndex = 0;
let votes = {{}};
try {{ votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}") || {{}}; }} catch (_error) {{ votes = {{}}; }}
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
  votes[ITEMS[currentIndex].id] = choice;
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(votes)); }} catch (_error) {{}}
  render();
  if (currentIndex < ITEMS.length - 1) setTimeout(() => {{ currentIndex += 1; render(); }}, 160);
}}
document.getElementById("btn-prev").addEventListener("click", () => {{ currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length; render(); }});
document.getElementById("btn-next").addEventListener("click", () => {{ currentIndex = (currentIndex + 1) % ITEMS.length; render(); }});
document.getElementById("btn-left").addEventListener("click", () => castVote("left"));
document.getElementById("btn-tie").addEventListener("click", () => castVote("tie"));
document.getElementById("btn-right").addEventListener("click", () => castVote("right"));
document.getElementById("btn-export").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{ ballot: "primary", votes, exported_at: new Date().toISOString() }}, null, 2)], {{ type: "application/json" }});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "votes_phase4c_dom_rebuild.json";
  link.click();
  URL.revokeObjectURL(link.href);
}});
window.addEventListener("keydown", (event) => {{
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if (key === "1") castVote("left");
  else if (key === "2") castVote("right");
  else if (key === "t") castVote("tie");
  else if (key === "arrowleft") {{ currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length; render(); }}
  else if (key === "arrowright") {{ currentIndex = (currentIndex + 1) % ITEMS.length; render(); }}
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

        canvas.save(ARTIFACT_ROOT / f"rebuild4c_pair_{pair_number:02d}.png", format="PNG")


def _build_blind_ballot(winners_by_site: dict[str, dict[str, dict[str, object]]]) -> None:
    if BALLOT_PRIMARY_ROOT.exists():
        shutil.rmtree(BALLOT_PRIMARY_ROOT)
    BALLOT_PRIMARY_ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(303)
    ballot_items: list[dict[str, str]] = []
    answer_key: dict[str, dict[str, dict[str, str]]] = {"primary": {}}

    for site_spec in SITES:
        site_id = site_spec["id"]
        short_id = site_spec["short_id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        shutil.copy2(ref_png, BALLOT_PRIMARY_ROOT / f"{short_id}_ref.png")

        arm_pair = [
            ("helium_craft_bon4", str(winners_by_site[site_id]["helium_craft_bon4"]["winner_png_path"])),
            ("helium_planish_v4c", str(winners_by_site[site_id]["helium_planish_v4c"]["winner_png_path"])),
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
        title="Blind Frontier Website Rebuild Review (Phase 4C)",
        subtitle=(
            "Target reference website on top. Below are two independent brand-neutral rebuilds "
            "generated by the same model. Left and Right positions are randomized. Pick which "
            "side captures the target craft, restraint, and anti-slop clarity better."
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
    votes = dict(json.loads(votes_path.read_text(encoding="utf-8")).get("votes", {}))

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
            if winner_arm == "helium_planish_v4c":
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
                "wins_helium_planish_v4c": wins_planish,
                "wins_helium_craft_bon4": wins_opponent,
                "ties": ties,
                "decisive_win_rate_planish": round((wins_planish / decisive) if decisive > 0 else 0.0, 4),
                "two_sided_binomial_p": round(binomial_p, 6),
                "details": details,
            },
            indent=2,
        )
    )


def _run_benchmark() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required in environment.")
    if not DOM_PROFILES_PATH.is_file():
        raise FileNotFoundError(f"Missing DOM profiles: {DOM_PROFILES_PATH}")

    loupe_command = _resolve_loupe_command()
    raw_dom_profiles = json.loads(DOM_PROFILES_PATH.read_text(encoding="utf-8"))["profiles"]
    m_canon_by_id = {str(entry["id"]): entry for entry in load_m_canon()}

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load checkpoints.")

    # Step 1: Fuse DOM computed tokens with border-pixel polarity fallback when transparent.
    profiles: dict[str, dict[str, object]] = {}
    ref_vectors: dict[str, dict[str, np.ndarray]] = {}
    for site_spec in SITES:
        site_id = site_spec["id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        profile = _fuse_dom_and_pixel_profile(raw_dom_profiles[site_id], ref_png)
        profiles[site_id] = profile

        canon_entry = m_canon_by_id[site_id]
        ref_taste = np.asarray(canon_entry["taste_embedding"], dtype=np.float64)
        ref_taste = ref_taste / max(float(np.linalg.norm(ref_taste)), 1e-8)
        ref_style = np.asarray(canon_entry["style_embedding"], dtype=np.float64)
        ref_style = ref_style / max(float(np.linalg.norm(ref_style)), 1e-8)
        with Image.open(ref_png) as opened_ref:
            ref_palette = extract_palette_moments(opened_ref.convert("RGB"))[:5].astype(np.float64)
        ref_siglip_raw, ref_dino_raw = _extract_raw_backbone_pair(scorer, ref_png)
        ref_vectors[site_id] = {
            "taste": ref_taste,
            "style": ref_style,
            "palette": ref_palette,
            "siglip_raw": ref_siglip_raw,
            "dino_raw": ref_dino_raw,
        }
        print(
            f"[phase4c] profile {site_id:20s}: {profile['polarity']:5s} ({profile['ground_source']}) "
            f"bg={profile['ground_hex']} surf={profile['surface_hex']} ink={profile['ink_hex']} "
            f"accent={profile['accent_hex']} voice={profile['font_voice']}/{profile['google_font_suggestion']} "
            f"max_words={profile['target_word_budget']}",
            flush=True,
        )

    # Step 2: Generate 16 fresh Arm B candidates (reusing Phase 4B cached Arm A neutral pages!).
    usage_records: list[dict[str, object]] = []
    prompt_lookup = {
        site_spec["id"]: "\n\n".join(
            [site_spec["brief"], _format_dom_antislop_brief(profiles[site_spec["id"]]), SHARED_HTML_CONSTRAINT]
        )
        for site_spec in SITES
    }
    generation_jobs = [
        (
            site_spec["id"],
            f"r1_k{sample_index}",
            PAGES_ROOT / site_spec["id"] / f"planish_r1_k{sample_index}.html",
            USAGE_ROOT / site_spec["id"] / f"planish_r1_k{sample_index}.json",
        )
        for site_spec in SITES
        for sample_index in range(CANDIDATE_COUNT)
    ]
    print(f"[phase4c] Generating {len(generation_jobs)} Arm B candidates via {GEMINI_MODEL} (reusing Phase 4B Arm A)...", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(
                _generate_cached_html,
                prompt_text=prompt_lookup[site_id],
                html_out_path=html_path,
                usage_out_path=usage_path,
                temperature=CANDIDATE_TEMPERATURE,
                api_key=api_key,
            ): (site_id, tag)
            for site_id, tag, html_path, usage_path in generation_jobs
        }
        for future in as_completed(future_map):
            site_id, tag = future_map[future]
            usage_record = future.result()
            usage_record["site_id"] = site_id
            usage_record["tag"] = tag
            usage_records.append(usage_record)
            print(
                f"  gen {site_id}/{tag}: {usage_record['bytes']} B, "
                f"in={usage_record['prompt_tokens']} out={usage_record['completion_tokens']} thoughts={usage_record['thoughts_tokens']}",
                flush=True,
            )

    # Step 3: Score reused Phase 4B Arm A and fresh Phase 4C Arm B.
    neutral_candidates: dict[str, list[dict[str, object]]] = {}
    planish_candidates: dict[str, list[dict[str, object]]] = {}
    refine_triggers: dict[str, dict[str, object]] = {}

    for site_spec in SITES:
        site_id = site_spec["id"]
        vectors = ref_vectors[site_id]
        target_words = int(profiles[site_id]["target_word_budget"])
        neutral_list: list[dict[str, object]] = []
        planish_list: list[dict[str, object]] = []

        for sample_index in range(CANDIDATE_COUNT):
            neutral_html = PHASE4B_PAGES_ROOT / site_id / f"neutral_k{sample_index}.html"
            neutral_proof = PHASE4B_PROOFS_ROOT / site_id / f"neutral_k{sample_index}"
            neutral_loupe = _capture_loupe_vdet_and_png(neutral_html, neutral_proof, loupe_command)
            neutral_metrics = _score_candidate(
                scorer,
                Path(str(neutral_loupe["png_path"])),
                neutral_html,
                neutral_loupe["craft"],
                target_words,
                vectors["taste"],
                vectors["style"],
                vectors["palette"],
                vectors["siglip_raw"],
                vectors["dino_raw"],
            )
            neutral_list.append(
                {
                    "tag": f"k{sample_index}",
                    "html_path": str(neutral_html),
                    "png_path": str(neutral_loupe["png_path"]),
                    "rgb_std": neutral_loupe["rgb_std"],
                    "is_blank": neutral_loupe["is_blank"],
                    "metrics": neutral_metrics,
                }
            )

            planish_html = PAGES_ROOT / site_id / f"planish_r1_k{sample_index}.html"
            planish_proof = PROOFS_ROOT / site_id / f"planish_r1_k{sample_index}"
            planish_loupe = _capture_loupe_vdet_and_png(planish_html, planish_proof, loupe_command)
            planish_metrics = _score_candidate(
                scorer,
                Path(str(planish_loupe["png_path"])),
                planish_html,
                planish_loupe["craft"],
                target_words,
                vectors["taste"],
                vectors["style"],
                vectors["palette"],
                vectors["siglip_raw"],
                vectors["dino_raw"],
            )
            planish_list.append(
                {
                    "tag": f"r1_k{sample_index}",
                    "html_path": str(planish_html),
                    "png_path": str(planish_loupe["png_path"]),
                    "rgb_std": planish_loupe["rgb_std"],
                    "is_blank": planish_loupe["is_blank"],
                    "metrics": planish_metrics,
                }
            )

        neutral_candidates[site_id] = neutral_list
        planish_candidates[site_id] = planish_list
        r1_best = max(planish_list, key=lambda item: _selection_sort_key(item["metrics"]))
        r1_findings = int(r1_best["metrics"]["n_findings"])
        r1_slop = float(r1_best["metrics"]["ui_slop_penalty"])
        should_refine = (r1_findings > 0) or (r1_slop >= 0.25)
        refine_triggers[site_id] = {
            "triggered": should_refine,
            "r1_best_tag": str(r1_best["tag"]),
            "r1_best_findings": r1_findings,
            "r1_best_ui_slop": r1_slop,
            "accepted": False,
        }
        print(
            f"  scored {site_id}: b_r1_slop={[round(x['metrics']['ui_slop_penalty'], 2) for x in planish_list]} "
            f"b_r1_f={[x['metrics']['n_findings'] for x in planish_list]} "
            f"| refine_gate={should_refine} (f={r1_findings}, ui_slop={r1_slop:.2f})",
            flush=True,
        )

    # Step 4: Surgical gated refine pass.
    refine_jobs = []
    for site_spec in SITES:
        site_id = site_spec["id"]
        if not bool(refine_triggers[site_id]["triggered"]):
            continue
        r1_best = max(planish_candidates[site_id], key=lambda item: _selection_sort_key(item["metrics"]))
        draft_html = Path(str(r1_best["html_path"])).read_text(encoding="utf-8", errors="replace")
        refine_prompt = _build_surgical_refine_prompt(site_spec, profiles[site_id], draft_html, r1_best["metrics"])
        refine_jobs.append(
            (
                site_id,
                refine_prompt,
                PAGES_ROOT / site_id / "planish_r2_refined.html",
                USAGE_ROOT / site_id / "planish_r2_refined.json",
            )
        )

    if refine_jobs:
        print(f"[phase4c] Running {len(refine_jobs)} surgical gated refine pass(es)...", flush=True)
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
                usage_record["tag"] = "r2_refined"
                usage_records.append(usage_record)
                print(
                    f"  refine {site_id}: {usage_record['bytes']} B, "
                    f"in={usage_record['prompt_tokens']} out={usage_record['completion_tokens']} thoughts={usage_record['thoughts_tokens']}",
                    flush=True,
                )

    # Step 5: Final selection + persistent proofs + summary.
    winners_by_site: dict[str, dict[str, dict[str, object]]] = {}
    blank_count = 0
    device_seen = ""
    human_taste_flags: list[bool] = []

    for site_spec in SITES:
        site_id = site_spec["id"]
        vectors = ref_vectors[site_id]
        target_words = int(profiles[site_id]["target_word_budget"])
        r1_best = max(planish_candidates[site_id], key=lambda item: _selection_sort_key(item["metrics"]))
        winner_b = r1_best

        if bool(refine_triggers[site_id]["triggered"]):
            r2_html = PAGES_ROOT / site_id / "planish_r2_refined.html"
            r2_loupe = _capture_loupe_vdet_and_png(r2_html, PROOFS_ROOT / site_id / "planish_r2_refined", loupe_command)
            r2_metrics = _score_candidate(
                scorer,
                Path(str(r2_loupe["png_path"])),
                r2_html,
                r2_loupe["craft"],
                target_words,
                vectors["taste"],
                vectors["style"],
                vectors["palette"],
                vectors["siglip_raw"],
                vectors["dino_raw"],
            )
            r1_m = r1_best["metrics"]
            no_pass_regression = int(bool(r2_metrics["passed_loupe"])) >= int(bool(r1_m["passed_loupe"]))
            improved_any = (
                int(r2_metrics["n_findings"]) < int(r1_m["n_findings"])
                or float(r2_metrics["ui_slop_penalty"]) < float(r1_m["ui_slop_penalty"]) - 0.05
            )
            kept_ref = float(r2_metrics["ref_align_score"]) >= float(r1_m["ref_align_score"]) - 0.08
            if no_pass_regression and improved_any and kept_ref:
                winner_b = {
                    "tag": "r2_refined",
                    "html_path": str(r2_html),
                    "png_path": str(r2_loupe["png_path"]),
                    "rgb_std": r2_loupe["rgb_std"],
                    "is_blank": r2_loupe["is_blank"],
                    "metrics": r2_metrics,
                }
                refine_triggers[site_id]["accepted"] = True

        winner_a2 = max(neutral_candidates[site_id], key=lambda item: _vdet_sort_key(item["metrics"]))
        site_winners: dict[str, dict[str, object]] = {}
        for arm_name, chosen in (("helium_craft_bon4", winner_a2), ("helium_planish_v4c", winner_b)):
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
    for arm_name in ("helium_craft_bon4", "helium_planish_v4c"):
        rows = [winners_by_site[site_spec["id"]][arm_name] for site_spec in SITES]
        arm_summaries[arm_name] = {
            "count": len(rows),
            "loupe_pass_rate": round(sum(1 for row in rows if row["passed_loupe"]) / len(rows), 4),
            "mean_v_det": round(float(np.mean([row["v_det"] for row in rows])), 4),
            "mean_n_findings": round(float(np.mean([row["n_findings"] for row in rows])), 4),
            "mean_ui_slop_penalty": round(float(np.mean([row["ui_slop_penalty"] for row in rows])), 4),
            "mean_word_count": round(float(np.mean([row["word_count"] for row in rows])), 1),
            "mean_eyebrows": round(float(np.mean([row["eyebrow_count"] for row in rows])), 2),
            "mean_chips": round(float(np.mean([row["chip_count"] for row in rows])), 2),
            "mean_raw_combined_cos": round(float(np.mean([row["raw_combined_cos_to_ref"] for row in rows])), 4),
            "mean_palette_l1_to_ref": round(float(np.mean([row["palette_l1_to_ref"] for row in rows])), 4),
            "mean_ref_align_in_loop": round(float(np.mean([row["ref_align_score"] for row in rows])), 4),
        }

    _build_blind_ballot(winners_by_site)

    public_sites = {
        site_id: {
            arm_name: {key: value for key, value in row.items() if key != "winner_png_path"}
            for arm_name, row in site_map.items()
        }
        for site_id, site_map in winners_by_site.items()
    }
    scorecard = {
        "benchmark": "phase4c_dom_antislop_rebuild",
        "generator_model": GEMINI_MODEL,
        "thinking_level": THINKING_LEVEL,
        "google_fonts_unlocked": True,
        "arm_a_reused_from_phase4b": True,
        "device": device_seen,
        "human_taste_loaded_all": bool(all(human_taste_flags)) if human_taste_flags else False,
        "blank_winner_renders": blank_count,
        "refine_gate": {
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
        "fused_profiles": profiles,
        "arm_summaries": arm_summaries,
        "per_site": public_sites,
        "blind_ballot": {
            "primary_relative_path": "data/phase4c_dom_rebuild/review.html",
            "human_votes_status": "pending",
        },
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n[phase4c] SUMMARY:", flush=True)
    print(
        f"  device={device_seen} human_taste_loaded_all={scorecard['human_taste_loaded_all']} "
        f"blank_winners={blank_count} refine_triggered={scorecard['refine_gate']['triggered_count']}/4 "
        f"accepted={scorecard['refine_gate']['accepted_count']}/4",
        flush=True,
    )
    print(
        f"  tokens (Arm B only): calls={len(usage_records)} in={total_prompt} out={total_completion} "
        f"thoughts={total_thoughts} total={total_prompt + total_completion + total_thoughts}",
        flush=True,
    )
    for arm_name, summary in arm_summaries.items():
        print(
            f"  {arm_name:18s} | pass={summary['loupe_pass_rate']:.2f} v_det={summary['mean_v_det']:.3f} "
            f"f={summary['mean_n_findings']:.2f} ui_slop={summary['mean_ui_slop_penalty']:.3f} "
            f"words={summary['mean_word_count']:.0f} eye={summary['mean_eyebrows']:.2f} chip={summary['mean_chips']:.2f} "
            f"raw_avg={summary['mean_raw_combined_cos']:.3f} pal_l1={summary['mean_palette_l1_to_ref']:.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4C DOM computed-style + anti-slop frontier rebuild.")
    parser.add_argument("--score-votes", type=Path, default=None, help="Score exported blind votes JSON.")
    arguments = parser.parse_args()
    if arguments.score_votes is not None:
        _score_exported_votes(arguments.score_votes)
        return
    _run_benchmark()


if __name__ == "__main__":
    main()
