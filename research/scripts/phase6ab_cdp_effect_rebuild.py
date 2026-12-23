"""Phase 6A+6B: CDP Wide-Gamut/Multi-Band Color + CSS Lighting/Hover/Motion Rebuild Benchmark.

Compares apples-to-apples against accepted Phase 5C (`v0.3.0`) outputs on the 4 frontier
sites (`linear`, `teenage_engineering`, `rauno`, `stripe`):
1. Uses live CDP blueprint (`extract_cdp_blueprint.mjs`) fused with `M_canon` dominant
   rendered pixels (immune to invisible outer wrapper colors like Linear's `#818282`).
2. Anchors generation in exact OKLCH/hex surface palettes, section bands, CSS effects
   (backdrop-filter, hairline gradient borders, shadows, masks, blend modes, filters),
   `:hover` diffs, transitions, and `@keyframes` while enforcing clean-room & anti-slop rules.
3. Closes a bounded 2-round repair loop using `loupe` findings + CIEDE2000 worst color gaps
   + missing CSS effect/hover/motion parity directives.
4. Outputs randomized blind 3-panel PNGs (`Target | Left | Right`) and a spoiler-free ballot.
"""

from __future__ import annotations

import base64
import html
import io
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

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.anti_slop import audit_ui_slop
from planish.color_fidelity import (
    compute_effect_motion_parity,
    compute_palette_delta_e,
    delta_e_2000,
    extract_dominant_palette_from_png,
    parse_css_color_to_srgb,
    srgb_to_hex,
    srgb_to_oklch,
)
from planish.inference import get_ui_scorer
from planish.ui_features import compute_loupe_vdet, extract_palette_moments, make_wireframe_view
from planish.visual_diff import extract_loupe_finding_details

M_CANON_PROOFS_ROOT = REPO_ROOT / "data" / "m_canon" / "proofs"
PHASE4C_SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase4c_dom_rebuild.json"
PHASE5C_SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase5c_visual_craft_repair.json"
PHASE5A_PAGES_ROOT = REPO_ROOT / "data" / "phase5a_vlm_visual" / "pages"
PHASE5A_PROOFS_ROOT = REPO_ROOT / "data" / "phase5a_vlm_visual" / "proofs"
PHASE5C_PAGES_ROOT = REPO_ROOT / "data" / "phase5c_visual_craft_repair" / "pages"
PHASE5C_PROOFS_ROOT = REPO_ROOT / "data" / "phase5c_visual_craft_repair" / "proofs"

WORK_ROOT = REPO_ROOT / "data" / "phase6_cdp_blueprint"
BLUEPRINTS_PATH = WORK_ROOT / "cdp_blueprints.json"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
CAND_BPS_ROOT = WORK_ROOT / "candidate_blueprints"
BASELINE_BPS_ROOT = WORK_ROOT / "baseline_5c_blueprints"
ANSWER_KEY_PATH = WORK_ROOT / "answer_key.json"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase6ab_cdp_effect_rebuild.json"
ARTIFACT_ROOT = (
    Path.home()
    / ".gemini"
    / "antigravity"
    / "brain"
    / "24cb3f33-f4db-4e63-89c6-7633ff300c5a"
)
BALLOT_MD_PATH = ARTIFACT_ROOT / "phase6ab-blind-ballot.md"
EXTRACTOR_SCRIPT = REPO_ROOT / "research" / "scripts" / "extract_cdp_blueprint.mjs"

GEMINI_MODEL = "gemini-4-helium"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)
THINKING_LEVEL = "medium"
GENERATE_TEMPERATURE = 0.35
REPAIR_TEMPERATURE = 0.25
MAX_REPAIR_ROUNDS = 2
INITIAL_MAX_OUTPUT_TOKENS = 24576
RETRY_MAX_OUTPUT_TOKENS = 32768
LOUPE_WAIT_MS = 1200
RANDOM_SEED = 20261224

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
            "connect capabilities, a dark navy developer API code section with response JSON, "
            "and a crisp platform scale metrics strip above a light tinted footer."
        ),
    },
]

SHARED_HTML_CONSTRAINT = (
    "Output ONLY a single complete, valid, self-contained HTML5 document starting with "
    "<!DOCTYPE html> and ending with </html>. Put all CSS inside a single inline <style> tag. "
    "You MAY load 1 or 2 Google Fonts from https://fonts.googleapis.com/css2?... and include a "
    "small clean-room inline <script> for subtle interactive hover spotlight or tactile controls. "
    "Do NOT load any external image URLs or external JS CDNs, and do NOT copy trademarks, logos, "
    "verbatim SVGs, or proprietary copy from the reference. Target a 1440x900 desktop viewport "
    "with zero horizontal overflow, zero overlapping text, WCAG AA contrast (>= 4.5:1 body text), "
    "zero eyebrow/kicker labels, zero decorative pill chips or pulsing dots, and terse copy."
)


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


def _gemini_multimodal_call(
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
            with urllib.request.urlopen(http_request, timeout=220) as http_response:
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
) -> dict[str, object]:
    if html_out_path.is_file() and html_out_path.stat().st_size > 200 and usage_out_path.is_file():
        return json.loads(usage_out_path.read_text(encoding="utf-8"))

    html_out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text, usage = _gemini_multimodal_call(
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
        retry_text, retry_usage = _gemini_multimodal_call(
            prompt_text + "\nKeep CSS/SVG concise so the full HTML finishes cleanly before </html>.",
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
    record: dict[str, object] = {
        "model": GEMINI_MODEL,
        "images_sent": sum(1 for item in image_paths if item.is_file()),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "thoughts_tokens": total_thoughts,
        "total_tokens": total_prompt + total_completion + total_thoughts,
        "finish_reason": usage["finish_reason"],
        "retried_truncation": retried,
        "bytes": html_out_path.stat().st_size,
    }
    usage_out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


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


def _run_cdp_extractor_single(html_path: Path, out_json: Path) -> dict[str, object]:
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    command = ["node", str(EXTRACTOR_SCRIPT), "--file", str(html_path), "--out", str(out_json)]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if completed.returncode != 0:
        raise RuntimeError(f"extract_cdp_blueprint failed: {completed.stderr[:300]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_cdp_extractor_batch(entries: list[dict[str, str]]) -> None:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    pending = [entry for entry in entries if not Path(entry["out"]).is_file()]
    if not pending:
        return
    manifest_path = WORK_ROOT / "_batch_manifest.json"
    manifest_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
    completed = subprocess.run(
        ["node", str(EXTRACTOR_SCRIPT), "--batch-json", str(manifest_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"batch extract_cdp_blueprint failed: {completed.stderr[:300]}")
    print(completed.stdout.strip())


def _fuse_reference_palette(ref_png: Path, ref_bp: dict[str, object]) -> list[dict[str, object]]:
    """Anchor shares in rendered pixels, enriched with distinct chromatic CDP tokens."""
    pixel_swatches = extract_dominant_palette_from_png(ref_png, max_colors=6, merge_delta_e=4.5)
    fused = list(pixel_swatches)

    cdp_swatches = ref_bp.get("surface_palette", [])
    if isinstance(cdp_swatches, list):
        for entry in cdp_swatches:
            if not isinstance(entry, dict):
                continue
            hex_val = str(entry.get("hex", ""))
            raw_val = str(entry.get("raw", ""))
            parsed = parse_css_color_to_srgb(hex_val)
            if parsed is None:
                continue
            rgb_tuple = (parsed[0], parsed[1], parsed[2])
            # Add chromatic/wide-gamut CDP tokens missed by median-cut if they cover meaningful area.
            share = float(entry.get("share", 0.0))
            is_wide = any(tag in raw_val.lower() for tag in ("oklch", "oklab", "lch", "display-p3"))
            max_ch = max(rgb_tuple)
            min_ch = min(rgb_tuple)
            sat = 0.0 if max_ch == 0 else (max_ch - min_ch) / max_ch
            if (share >= 0.02 and sat >= 0.25) or (is_wide and share >= 0.01):
                nearest_de = min(
                    delta_e_2000(rgb_tuple, tuple(int(item) for item in existing["rgb"]))
                    for existing in fused
                ) if fused else 999.0
                if nearest_de >= 8.0:
                    fused.append(
                        {
                            "hex": srgb_to_hex(rgb_tuple),
                            "rgb": list(rgb_tuple),
                            "oklch": srgb_to_oklch(rgb_tuple),
                            "share": round(max(0.03, min(share, 0.20)), 4),
                        }
                    )
    fused.sort(key=lambda item: float(item["share"]), reverse=True)
    total = sum(float(item["share"]) for item in fused) or 1.0
    for item in fused:
        item["share"] = round(float(item["share"]) / total, 4)
    return fused[:6]


def _format_cdp_blueprint_prompt(
    site_spec: dict[str, str],
    ref_bp: dict[str, object],
    fused_palette: list[dict[str, object]],
    target_words: int,
) -> str:
    typo = ref_bp.get("typography", {}) if isinstance(ref_bp.get("typography"), dict) else {}
    effects = ref_bp.get("css_effects", {}) if isinstance(ref_bp.get("css_effects"), dict) else {}
    motion = ref_bp.get("motion", {}) if isinstance(ref_bp.get("motion"), dict) else {}
    bands = ref_bp.get("section_bands", []) if isinstance(ref_bp.get("section_bands"), list) else []
    hover_diffs = ref_bp.get("hover_diffs", []) if isinstance(ref_bp.get("hover_diffs"), list) else []

    palette_lines = [
        f"  - {item['hex']} ({item['oklch']}): target area share ~{round(float(item['share']) * 100)}%"
        for item in fused_palette
    ]

    band_lines: list[str] = []
    seen_band_bg: list[str] = []
    for band in bands:
        if not isinstance(band, dict):
            continue
        bg_hex = band.get("bg_hex")
        if not bg_hex:
            continue
        if not seen_band_bg or seen_band_bg[-1] != bg_hex:
            seen_band_bg.append(str(bg_hex))
            band_lines.append(f"  - {band.get('tag', 'section')} @ y~{band.get('y', 0)}px -> {bg_hex}")

    effect_lines: list[str] = []
    if effects.get("gradients"):
        effect_lines.append(f"  - CSS gradients: {'; '.join(str(x)[:110] for x in list(effects['gradients'])[:3])}")
    if effects.get("backdrop_filters"):
        effect_lines.append(f"  - Backdrop blur/glass: {', '.join(str(x) for x in list(effects['backdrop_filters'])[:3])}")
    if effects.get("box_shadows"):
        effect_lines.append(f"  - Shadows / inset hairlines: {'; '.join(str(x)[:110] for x in list(effects['box_shadows'])[:3])}")
    if effects.get("masks") or effects.get("clip_paths"):
        non_sr = [str(x) for x in list(effects.get("clip_paths", [])) if "inset(50%)" not in str(x).replace(" ", "")]
        if effects.get("masks") or non_sr:
            effect_lines.append(f"  - Masks/clips: {', '.join(list(str(x)[:60] for x in list(effects.get('masks', []))[:2]) + non_sr[:2])}")
    if effects.get("blend_modes"):
        effect_lines.append(f"  - Mix blend modes: {', '.join(str(x) for x in list(effects['blend_modes'])[:3])}")
    if effects.get("filter_effects"):
        effect_lines.append(f"  - CSS filters: {', '.join(str(x) for x in list(effects['filter_effects'])[:3])}")
    if int(effects.get("svg_gradients", 0)) > 0 or int(effects.get("svg_filters", 0)) > 0:
        effect_lines.append(
            f"  - Inline SVG depth: {effects.get('svg_gradients', 0)} SVG gradients, {effects.get('svg_filters', 0)} SVG filters (recreate original clean-room inline SVG art)"
        )
    if effects.get("canvases"):
        effect_lines.append(
            "  - Atmospheric hero canvas present on reference: recreate the mood cleanly via layered radial-gradients + subtle CSS/SVG or lightweight inline canvas wave (clean-room, zero copied shaders)."
        )
    if not effect_lines:
        effect_lines.append("  - Reference is deliberately flat and quiet: avoid heavy shadows, blur glass, or decorative gradients.")

    motion_lines: list[str] = []
    transitions = motion.get("transitions", [])
    if isinstance(transitions, list) and transitions:
        sample_trans = [
            f"{item.get('property')} {item.get('duration_ms')}ms {item.get('easing')}"
            for item in transitions[:5]
            if isinstance(item, dict)
        ]
        motion_lines.append(f"  - CSS transitions: {'; '.join(sample_trans)}")
    kf_names = motion.get("keyframes_names", [])
    if isinstance(kf_names, list) and kf_names:
        motion_lines.append(f"  - @keyframes motion feel: include subtle clean-room @keyframes inspired by ({', '.join(str(n) for n in kf_names[:5])})")
    if hover_diffs:
        hover_samples = []
        for h_item in hover_diffs[:3]:
            if isinstance(h_item, dict) and isinstance(h_item.get("diffs"), dict):
                desc = ", ".join(f"{prop}: {diff_value.get('from')} -> {diff_value.get('to')}" for prop, diff_value in h_item["diffs"].items())
                hover_samples.append(desc)
        if hover_samples:
            motion_lines.append(f"  - Real :hover diffs: {'; '.join(hover_samples)}")
    if not motion_lines:
        motion_lines.append("  - Restraint motion: keep transitions minimal (150ms subtle opacity/color only if helpful).")

    google_font = str(typo.get("google_font_suggestion", "Inter"))
    h1_size = str(typo.get("h1_font_size", "48px"))
    h1_weight = str(typo.get("h1_font_weight", "500"))
    h1_ls = str(typo.get("h1_letter_spacing", "-0.02em"))
    body_size = str(typo.get("body_font_size", "16px"))
    button_radius = str(ref_bp.get("button_radius", "6px"))

    prompt_sections = [
        f"You are rebuilding the visual craft, exact color proportions, CSS lighting, and motion character inspired by {site_spec['label']} ({site_spec['domain']}) as a completely original clean-room brand page.",
        "Image 1 is the target desktop screenshot (above the fold). Image 2 (if attached) shows the scrolled view.",
        f"PROJECT BRIEF:\n{site_spec['brief']}",
        "1. EXACT AREA-WEIGHTED REFERENCE COLOR PALETTE (use these exact hex / OKLCH values and proportions):",
        *palette_lines,
        f"  - Primary accent token: {ref_bp.get('accent_hex', '')} ({ref_bp.get('accent_mode', 'monochrome')})",
    ]
    if band_lines:
        prompt_sections.extend(["2. SECTION BAND PROGRESSION:", *band_lines])
    prompt_sections.extend(
        [
            "3. TYPOGRAPHY & GEOMETRY:",
            f"  - Load Google Font '{google_font}' (+ 'IBM Plex Mono' if code/specs appear) with clean system fallback.",
            f"  - Scale: h1 {h1_size} / weight {h1_weight} / letter-spacing {h1_ls}, body {body_size}, button radius {button_radius}.",
            "4. REFERENCE-CONDITIONED CSS EFFECTS & LIGHTING (reproduce ONLY what the reference actually uses):",
            *effect_lines,
            "5. HOVER STATES & MOTION TOKENS (implement real CSS transitions, :hover states, and subtle @keyframes):",
            *motion_lines,
            "6. STRICT CLEAN-ROOM & ANTI-SLOP RULES:",
            f"  - Keep total visible body words <= {target_words}.",
            "  - ZERO eyebrow/kicker labels above headings, ZERO decorative pill chips/status dots, ZERO AI buzzwords.",
            "  - Do NOT invent blur/drop-shadow/gradients if Section 4 says the reference is flat.",
            "  - Match the spatial rhythm, negative space, and exact focal balance of Image 1 while keeping 100% original fictional copy.",
            SHARED_HTML_CONSTRAINT,
        ]
    )
    return "\n".join(prompt_sections)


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
    html_path: Path,
    png_path: Path,
    loupe_payload: dict[str, object],
    ref_bp: dict[str, object],
    cand_bp: dict[str, object],
    ref_palette_fused: list[dict[str, object]],
    target_words: int,
    ref_vectors: dict[str, np.ndarray],
) -> dict[str, object]:
    craft = compute_loupe_vdet(loupe_payload)
    findings = extract_loupe_finding_details(loupe_payload)
    neural = scorer.score_image(png_path, html_path=html_path)
    cand_sig, cand_dino = _extract_raw_backbone_pair(scorer, png_path)
    raw_sig = float(np.dot(cand_sig, ref_vectors["siglip"]))
    raw_dino = float(np.dot(cand_dino, ref_vectors["dino"]))
    with Image.open(png_path) as opened_image:
        cand_pal_moments = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
    pal_l1 = float(np.mean(np.abs(cand_pal_moments - ref_vectors["palette"])))
    cand_swatches = extract_dominant_palette_from_png(png_path, max_colors=6, merge_delta_e=4.5)
    de_stats = compute_palette_delta_e(ref_palette_fused, cand_swatches)
    effect_parity = compute_effect_motion_parity(ref_bp, cand_bp)
    anti_slop = audit_ui_slop(html_path.read_text(encoding="utf-8", errors="replace"), max_words=target_words)
    anti_counts = anti_slop["counts"]
    assert isinstance(anti_counts, dict)
    return {
        "v_det": round(float(craft["v_det"]), 4),
        "n_findings": int(craft["n_findings"]),
        "passed_loupe": bool(craft["passed"]),
        "finding_details": findings,
        "craft_pred": round(float(neural["craft_pred"]), 4),
        "raw_siglip_cos_to_ref": round(raw_sig, 4),
        "raw_dinov2_wire_cos_to_ref": round(raw_dino, 4),
        "raw_combined_cos_to_ref": round(0.5 * (raw_sig + raw_dino), 4),
        "palette_l1_to_ref": round(pal_l1, 4),
        "palette_de2000": de_stats,
        "effect_motion_parity": effect_parity,
        "ui_slop_penalty": float(anti_slop["ui_slop_penalty"]),
        "word_count": int(anti_counts["word_count"]),
        "eyebrow_count": int(anti_counts["eyebrow_count"]),
        "chip_count": int(anti_counts["chip_count"]),
        "cand_swatches": cand_swatches,
    }


def _micro_slop_ok(metrics: dict[str, object], target_words: int) -> bool:
    return (
        int(metrics["eyebrow_count"]) == 0
        and int(metrics["chip_count"]) <= 1
        and int(metrics["word_count"]) <= int(target_words * 1.15)
    )


def _needs_repair(metrics: dict[str, object], target_words: int) -> bool:
    de_stats = metrics["palette_de2000"]
    parity = metrics["effect_motion_parity"]
    assert isinstance(de_stats, dict) and isinstance(parity, dict)
    return (
        int(metrics["n_findings"]) > 0
        or not _micro_slop_ok(metrics, target_words)
        or float(de_stats["recall_de2000"]) > 6.5
        or float(parity["overall_parity"]) < 0.72
    )


def _composite_rank(metrics: dict[str, object]) -> float:
    de_stats = metrics["palette_de2000"]
    parity = metrics["effect_motion_parity"]
    assert isinstance(de_stats, dict) and isinstance(parity, dict)
    return (
        -0.025 * float(de_stats["symmetric_de2000"])
        + 0.35 * float(parity["overall_parity"])
        + 0.65 * float(metrics["raw_combined_cos_to_ref"])
    )


def _build_repair_prompt(
    site_spec: dict[str, str],
    current_html: str,
    metrics: dict[str, object],
    ref_palette_fused: list[dict[str, object]],
    target_words: int,
) -> str:
    lines = [
        f"Surgically repair this clean-room {site_spec['label']} HTML draft.",
        "Image 1 is the target reference screenshot. Image 2 is your current rendered draft.",
    ]
    findings = list(metrics["finding_details"])
    if findings:
        lines.append("1. FIX ALL DETERMINISTIC `loupe` CRAFT FINDINGS:")
        for item in findings:
            lines.append(f"  - ({item['severity']}) {item['kind']} [{item['selector']}]: {item['message']}")
    if not _micro_slop_ok(metrics, target_words):
        lines.append(
            f"2. FIX ANTI-SLOP: eyebrows={metrics['eyebrow_count']}, chips={metrics['chip_count']}, "
            f"words={metrics['word_count']} (keep <= {target_words}, zero eyebrows/chips/buzzwords)."
        )
    de_stats = metrics["palette_de2000"]
    assert isinstance(de_stats, dict)
    if float(de_stats["recall_de2000"]) > 6.5:
        lines.append(f"3. CLOSE PERCEPTUAL COLOR GAP (current recall Delta-E2000 = {de_stats['recall_de2000']}):")
        for gap in list(de_stats["worst_gaps"])[:4]:
            lines.append(
                f"  - Reference {gap['ref_hex']} (~{round(float(gap['ref_share']) * 100)}% area) "
                f"nearest in draft is {gap['nearest_cand_hex']} (Delta-E2000={gap['delta_e']})"
            )
        lines.append(
            "  Target palette: "
            + ", ".join(f"{item['hex']} ({round(float(item['share']) * 100)}%)" for item in ref_palette_fused)
        )
    parity = metrics["effect_motion_parity"]
    assert isinstance(parity, dict)
    missing_effects = list(parity["missing_effects"])
    if missing_effects:
        lines.append(f"4. CLOSE CSS EFFECT / HOVER / MOTION GAPS (current parity={parity['overall_parity']}):")
        for note in missing_effects:
            lines.append(f"  - {note}")

    lines.extend(
        [
            "Preserve the overall spatial hierarchy and keep every change surgical.",
            SHARED_HTML_CONSTRAINT,
            "CURRENT HTML DRAFT:",
            current_html,
        ]
    )
    return "\n".join(lines)


def _build_blind_panel_png(
    ref_png: Path,
    left_png: Path,
    right_png: Path,
    out_path: Path,
    pair_label: str,
) -> None:
    panel_width = 560
    panel_height = 350
    margin = 18
    header_height = 46
    total_width = panel_width * 3 + margin * 4
    total_height = panel_height + header_height + margin * 2
    canvas = Image.new("RGB", (total_width, total_height), (245, 245, 247))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    labels = [
        (f"{pair_label}  |  Target Reference", ref_png),
        ("Left", left_png),
        ("Right", right_png),
    ]
    for index, (title, image_path) in enumerate(labels):
        offset_x = margin + index * (panel_width + margin)
        draw.text((offset_x, 14), title, fill=(24, 24, 27), font=font)
        with Image.open(image_path) as opened_image:
            rgb_image = opened_image.convert("RGB")
            cropped = rgb_image.crop((0, 0, rgb_image.width, min(rgb_image.height, int(rgb_image.width * 900 / 1440))))
            resized = cropped.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(resized, (offset_x, header_height))
        draw.rectangle([offset_x - 1, header_height - 1, offset_x + panel_width, header_height + panel_height], outline=(212, 212, 216))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from environment.")
    loupe_command = _resolve_loupe_command()
    blueprints_data = json.loads(BLUEPRINTS_PATH.read_text(encoding="utf-8"))["profiles"]
    phase4c_data = json.loads(PHASE4C_SCORECARD_PATH.read_text(encoding="utf-8"))
    phase5c_data = json.loads(PHASE5C_SCORECARD_PATH.read_text(encoding="utf-8"))

    # Map accepted Phase 5C HTML & PNG paths for apples-to-apples comparison.
    baseline_paths: dict[str, tuple[Path, Path]] = {}
    batch_baseline_manifest: list[dict[str, str]] = []
    for site_spec in SITES:
        site_id = site_spec["id"]
        accepted_tag = str(phase5c_data["per_site"][site_id]["accepted_tag"])
        if accepted_tag == "base_vlm_ref":
            html_path = PHASE5A_PAGES_ROOT / site_id / "vlm_ref_visual.html"
            png_path = PHASE5A_PROOFS_ROOT / site_id / "vlm_ref_visual" / "desktop-light.png"
        else:
            html_path = PHASE5C_PAGES_ROOT / site_id / f"{accepted_tag}.html"
            png_path = PHASE5C_PROOFS_ROOT / site_id / accepted_tag / "desktop-light.png"
        baseline_paths[site_id] = (html_path, png_path)
        batch_baseline_manifest.append(
            {
                "id": f"base5c_{site_id}",
                "file": str(html_path),
                "out": str(BASELINE_BPS_ROOT / f"{site_id}.json"),
                "wait_ms": "1200",
            }
        )

    print("=== Extracting CDP blueprints for Phase 5C (`v0.3.0`) baseline outputs ===")
    _run_cdp_extractor_batch(batch_baseline_manifest)

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load.")
    total_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    per_site_results: dict[str, object] = {}

    for site_spec in SITES:
        site_id = site_spec["id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        ref_bp = blueprints_data[site_id]
        ref_scrolled = Path(str(ref_bp.get("frames", {}).get("scrolled", "")))
        ref_palette_fused = _fuse_reference_palette(ref_png, ref_bp)
        target_words = int(phase4c_data["fused_profiles"][site_id]["target_word_budget"])

        ref_sig, ref_dino = _extract_raw_backbone_pair(scorer, ref_png)
        with Image.open(ref_png) as opened_image:
            ref_pal_moments = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
        ref_vectors = {"siglip": ref_sig, "dino": ref_dino, "palette": ref_pal_moments}

        # Score Phase 5C baseline apples-to-apples.
        base_html, base_png = baseline_paths[site_id]
        base_bp = json.loads((BASELINE_BPS_ROOT / f"{site_id}.json").read_text(encoding="utf-8"))
        base_loupe_raw = (
            PHASE5C_PROOFS_ROOT
            / site_id
            / str(phase5c_data["per_site"][site_id]["accepted_tag"])
            / "loupe_raw.json"
        )
        if not base_loupe_raw.is_file():
            base_loupe_raw = PHASE5C_PROOFS_ROOT / site_id / "base_vlm_ref" / "loupe_raw.json"
        base_loupe_payload = json.loads(base_loupe_raw.read_text(encoding="utf-8"))
        base_metrics = _score_candidate(
            scorer,
            base_html,
            base_png,
            base_loupe_payload,
            ref_bp,
            base_bp,
            ref_palette_fused,
            target_words,
            ref_vectors,
        )

        # Stage 1: Phase 6A+6B CDP Blueprint-anchored generation.
        print(f"\n=== [{site_id}] Stage 1: Blueprint-anchored clean-room generation ===")
        gen_prompt = _format_cdp_blueprint_prompt(site_spec, ref_bp, ref_palette_fused, target_words)
        gen_images = [ref_png] + ([ref_scrolled] if ref_scrolled.is_file() else [])
        r0_html = PAGES_ROOT / site_id / "r0_blueprint.html"
        r0_usage_path = USAGE_ROOT / site_id / "r0_blueprint.json"
        r0_usage = _generate_cached_html(
            prompt_text=gen_prompt,
            image_paths=gen_images,
            html_out_path=r0_html,
            usage_out_path=r0_usage_path,
            temperature=GENERATE_TEMPERATURE,
            api_key=api_key,
        )
        total_usage["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens", "thoughts_tokens", "total_tokens"):
            total_usage[key] += int(r0_usage[key])

        r0_loupe, r0_png = _run_loupe(r0_html, PROOFS_ROOT / site_id / "r0_blueprint", loupe_command)
        r0_bp = _run_cdp_extractor_single(r0_html, CAND_BPS_ROOT / site_id / "r0_blueprint.json")
        best_tag = "r0_blueprint"
        best_html = r0_html
        best_png = r0_png
        best_metrics = _score_candidate(
            scorer, r0_html, r0_png, r0_loupe, ref_bp, r0_bp, ref_palette_fused, target_words, ref_vectors
        )
        print(
            f"  [r0] findings={best_metrics['n_findings']} v_det={best_metrics['v_det']} "
            f"de2000_sym={best_metrics['palette_de2000']['symmetric_de2000']} "
            f"de_rec={best_metrics['palette_de2000']['recall_de2000']} "
            f"parity={best_metrics['effect_motion_parity']['overall_parity']} "
            f"raw={best_metrics['raw_combined_cos_to_ref']} pal_l1={best_metrics['palette_l1_to_ref']}"
        )

        # Stage 2: Bounded surgical repair loop.
        rounds_log: list[dict[str, object]] = []
        base_raw_floor = float(best_metrics["raw_combined_cos_to_ref"]) - 0.04
        for round_index in range(1, MAX_REPAIR_ROUNDS + 1):
            if not _needs_repair(best_metrics, target_words):
                print(f"  [repair] All gates pass after {best_tag}. Stopping.")
                break
            tag = f"repair_r{round_index}"
            print(f"  [{tag}] Running surgical multimodal repair...")
            repair_prompt = _build_repair_prompt(
                site_spec,
                best_html.read_text(encoding="utf-8", errors="replace"),
                best_metrics,
                ref_palette_fused,
                target_words,
            )
            cand_html = PAGES_ROOT / site_id / f"{tag}.html"
            cand_usage_path = USAGE_ROOT / site_id / f"{tag}.json"
            cand_usage = _generate_cached_html(
                prompt_text=repair_prompt,
                image_paths=[ref_png, best_png],
                html_out_path=cand_html,
                usage_out_path=cand_usage_path,
                temperature=REPAIR_TEMPERATURE,
                api_key=api_key,
            )
            total_usage["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "thoughts_tokens", "total_tokens"):
                total_usage[key] += int(cand_usage[key])

            cand_loupe, cand_png = _run_loupe(cand_html, PROOFS_ROOT / site_id / tag, loupe_command)
            cand_bp = _run_cdp_extractor_single(cand_html, CAND_BPS_ROOT / site_id / f"{tag}.json")
            cand_metrics = _score_candidate(
                scorer, cand_html, cand_png, cand_loupe, ref_bp, cand_bp, ref_palette_fused, target_words, ref_vectors
            )

            best_findings = int(best_metrics["n_findings"])
            cand_findings = int(cand_metrics["n_findings"])
            best_slop_ok = _micro_slop_ok(best_metrics, target_words)
            cand_slop_ok = _micro_slop_ok(cand_metrics, target_words)
            raw_safe = float(cand_metrics["raw_combined_cos_to_ref"]) >= base_raw_floor

            accepted = False
            if cand_findings < best_findings and cand_slop_ok and raw_safe:
                accepted = True
            elif cand_findings == best_findings and cand_slop_ok and (not best_slop_ok):
                accepted = True
            elif (
                cand_findings <= best_findings
                and cand_slop_ok
                and raw_safe
                and _composite_rank(cand_metrics) > _composite_rank(best_metrics) + 0.005
            ):
                accepted = True

            print(
                f"  [{tag}] accepted={accepted} findings={cand_findings} v_det={cand_metrics['v_det']} "
                f"de2000_sym={cand_metrics['palette_de2000']['symmetric_de2000']} "
                f"de_rec={cand_metrics['palette_de2000']['recall_de2000']} "
                f"parity={cand_metrics['effect_motion_parity']['overall_parity']} "
                f"raw={cand_metrics['raw_combined_cos_to_ref']} pal_l1={cand_metrics['palette_l1_to_ref']}"
            )
            rounds_log.append({"round": round_index, "tag": tag, "accepted": accepted, "metrics": cand_metrics})
            if accepted:
                best_tag = tag
                best_html = cand_html
                best_png = cand_png
                best_metrics = cand_metrics

        per_site_results[site_id] = {
            "label": site_spec["label"],
            "accepted_tag": best_tag,
            "accepted_html": best_html.relative_to(REPO_ROOT).as_posix(),
            "accepted_png": best_png.relative_to(REPO_ROOT).as_posix(),
            "ref_palette_fused": ref_palette_fused,
            "baseline_5c": base_metrics,
            "phase6ab": best_metrics,
            "rounds": rounds_log,
        }

    # Build aggregate summary.
    def _mean(records: list[dict[str, object]], extractor) -> float:
        return round(float(np.mean([extractor(item) for item in records])), 4)

    base_list = [per_site_results[site["id"]]["baseline_5c"] for site in SITES]
    new_list = [per_site_results[site["id"]]["phase6ab"] for site in SITES]
    summary = {
        "baseline_5c": {
            "loupe_pass_rate": _mean(base_list, lambda item: 1.0 if item["passed_loupe"] else 0.0),
            "mean_v_det": _mean(base_list, lambda item: float(item["v_det"])),
            "mean_n_findings": _mean(base_list, lambda item: float(item["n_findings"])),
            "mean_recall_de2000": _mean(base_list, lambda item: float(item["palette_de2000"]["recall_de2000"])),
            "mean_symmetric_de2000": _mean(base_list, lambda item: float(item["palette_de2000"]["symmetric_de2000"])),
            "mean_palette_l1": _mean(base_list, lambda item: float(item["palette_l1_to_ref"])),
            "mean_effect_motion_parity": _mean(base_list, lambda item: float(item["effect_motion_parity"]["overall_parity"])),
            "mean_raw_combined_cos": _mean(base_list, lambda item: float(item["raw_combined_cos_to_ref"])),
            "mean_ui_slop": _mean(base_list, lambda item: float(item["ui_slop_penalty"])),
        },
        "phase6ab": {
            "loupe_pass_rate": _mean(new_list, lambda item: 1.0 if item["passed_loupe"] else 0.0),
            "mean_v_det": _mean(new_list, lambda item: float(item["v_det"])),
            "mean_n_findings": _mean(new_list, lambda item: float(item["n_findings"])),
            "mean_recall_de2000": _mean(new_list, lambda item: float(item["palette_de2000"]["recall_de2000"])),
            "mean_symmetric_de2000": _mean(new_list, lambda item: float(item["palette_de2000"]["symmetric_de2000"])),
            "mean_palette_l1": _mean(new_list, lambda item: float(item["palette_l1_to_ref"])),
            "mean_effect_motion_parity": _mean(new_list, lambda item: float(item["effect_motion_parity"]["overall_parity"])),
            "mean_raw_combined_cos": _mean(new_list, lambda item: float(item["raw_combined_cos_to_ref"])),
            "mean_ui_slop": _mean(new_list, lambda item: float(item["ui_slop_penalty"])),
        },
    }

    # Build randomized blind ballot comparing Phase 5C vs Phase 6A+6B.
    rng = random.Random(RANDOM_SEED)
    answer_key: dict[str, object] = {"seed": RANDOM_SEED, "pairs": {}}
    ballot_lines = [
        "# Blind A/B Ballot: Phase 6A+6B vs v0.3.0 (Phase 5C)",
        "",
        "Each row shows Target Reference on the left and two randomized candidates (`Left` and `Right`). Vote `left`, `right`, or `tie` for each pair based on color match, lighting/effects, hierarchy, and restraint.",
        "",
    ]
    for index, site_spec in enumerate(SITES, start=1):
        site_id = site_spec["id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        _, base_png = baseline_paths[site_id]
        new_png = REPO_ROOT / str(per_site_results[site_id]["accepted_png"])
        new_on_left = rng.random() < 0.5
        if new_on_left:
            left_png, right_png = new_png, base_png
            answer_key["pairs"][f"pair_{index:02d}"] = {"site": site_id, "left": "phase6ab", "right": "baseline_5c"}
        else:
            left_png, right_png = base_png, new_png
            answer_key["pairs"][f"pair_{index:02d}"] = {"site": site_id, "left": "baseline_5c", "right": "phase6ab"}

        out_png = ARTIFACT_ROOT / f"phase6ab_pair_{index:02d}.png"
        _build_blind_panel_png(ref_png, left_png, right_png, out_png, f"Pair {index:02d}")
        ballot_lines.extend(
            [
                f"## Pair {index:02d}",
                "",
                f"![Pair {index:02d}]({out_png.as_posix()})",
                "",
                f"- Reply format: `{index}: left / right / tie`",
                "",
            ]
        )

    ANSWER_KEY_PATH.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    BALLOT_MD_PATH.write_text("\n".join(ballot_lines), encoding="utf-8")

    payload = {
        "benchmark": "phase6ab_cdp_effect_rebuild",
        "generator_model": GEMINI_MODEL,
        "usage": total_usage,
        "summary": summary,
        "per_site": per_site_results,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved scorecard: {SCORECARD_PATH}")
    print(f"Saved blind ballot: {BALLOT_MD_PATH}")


if __name__ == "__main__":
    main()
