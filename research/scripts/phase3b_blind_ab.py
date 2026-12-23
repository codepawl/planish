"""Phase 3B: Unbiased Double-Blind A/B Benchmark for `planish`.

Protocol:
1. Single independent frozen LLM generator (`gemini-3.5-flash` via REST API,
   API key passed strictly in `x-goog-api-key` header, zero reference pixels,
   zero brand names).
2. Eight neutral UI briefs spanning eight distinct aesthetic contexts.
3. Three arms per brief:
   - `blind_1shot` (Arm A1): single direct generation from the neutral prompt.
   - `craft_bon4` (Arm A2): compute-matched N=4 samples from the neutral prompt,
     ranked strictly by `loupe` deterministic `V_det`.
   - `planish_guided` (Arm B): isolated `TasteStore` calibrated via 6 real
     `next_pair` / `record_choice` steps -> generic token/anti-slop brief
     (explicitly omitting `canon_references` brand names) -> N=4 candidates
     ranked by dual-checkpoint `score_render` -> 1 bounded critique-refine pass
     -> monotonic `argmax(total_monotonic)` selection.
4. Independent validation metrics (loupe `V_det`, findings, structural HTML
   cliche count, raw SigLIP+DINOv2 Vendi diversity) reported separately from
   in-loop reward metrics (`slop_prob`, `u_taste_proxy`, `total_monotonic`).
5. Two spoiler-free double-blind voting ballots:
   - `review.html` (primary: `craft_bon4` vs `planish_guided`)
   - `review_vs_1shot.html` (secondary: `blind_1shot` vs `planish_guided`)
   Randomization key stored strictly in `data/phase3b_blind_ab/answer_key.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import math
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

from planish.calibration import AXES, TasteStore
from planish.inference import get_ui_scorer
from planish.ui_features import compute_loupe_vdet, extract_html_structural_stats, make_wireframe_view

WORK_ROOT = REPO_ROOT / "data" / "phase3b_blind_ab"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
WINNER_PROOFS_ROOT = WORK_ROOT / "winner_proofs"
BALLOT_PRIMARY_ROOT = WORK_ROOT / "ballot_primary"
BALLOT_VS_ONESHOT_ROOT = WORK_ROOT / "ballot_vs_1shot"
STATE_DB_PATH = WORK_ROOT / "taste_state.db"
ANSWER_KEY_PATH = WORK_ROOT / "answer_key.json"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase3b_blind_ab.json"
DEFAULT_PREVIEW_PATH = (
    Path.home()
    / ".gemini"
    / "antigravity"
    / "brain"
    / "24cb3f33-f4db-4e63-89c6-7633ff300c5a"
    / "phase3b_blind_preview.png"
)

GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)

CANDIDATE_COUNT = 4
CANDIDATE_TEMPERATURE = 0.8
REFINE_TEMPERATURE = 0.4
INITIAL_MAX_OUTPUT_TOKENS = 12288
RETRY_MAX_OUTPUT_TOKENS = 16384
MAX_WORKERS = 4
BLANK_STD_THRESHOLD = 3.0

PROMPTS: list[dict[str, str]] = [
    {
        "id": "p01_issue_tracker",
        "title": "Meridian",
        "context": "dark_product",
        "target_template": "monochrome_brutalist",
        "brief": (
            "Design the desktop landing page for Meridian, a keyboard-first issue tracker "
            "and sprint triage workspace built for systems engineering teams. Include a top "
            "navigation bar, hero headline with primary call-to-action, an interactive-looking "
            "issue queue preview table (showing realistic IDs, priority states, assignees, and "
            "cycle labels), a concise workflow section covering triage/cycles/roadmaps, and a "
            "restrained footer."
        ),
    },
    {
        "id": "p02_finance_ledger",
        "title": "Kestrel Treasury",
        "context": "ledger",
        "target_template": "high_density_ledger",
        "brief": (
            "Design a desktop institutional cash-management and multi-currency ledger overview "
            "for Kestrel Treasury. Include a compact top bar with entity selector and period "
            "range, a clean KPI strip (total liquidity, net flow, pending settlement, FX exposure), "
            "a realistic multi-currency transaction ledger table with right-aligned tabular numbers "
            "and reconciliation statuses, and a subtle settlement summary panel."
        ),
    },
    {
        "id": "p03_dev_docs",
        "title": "Silt DB",
        "context": "docs",
        "target_template": "warm_paper_docs",
        "brief": (
            "Design a desktop documentation portal page for Silt DB, an embedded time-series "
            "database written for edge devices and local analytics. Include a left navigation "
            "sidebar with grouped sections, a readable main article column covering Quick Start "
            "and Retention Policies with realistic syntax-styled code blocks, a parameter reference "
            "table, and an on-this-page outline on the right."
        ),
    },
    {
        "id": "p04_hardware_synth",
        "title": "Vektor-04",
        "context": "hardware_showcase",
        "target_template": "split_contrast_showcase",
        "brief": (
            "Design a desktop product showcase page for Vektor-04, a portable 4-track FM "
            "hardware synthesizer and field recorder milled from anodized aluminum. Include a "
            "clean header, dramatic product hero featuring a detailed bespoke inline SVG "
            "illustration of the hardware unit with encoders/OLED screen/keys, a structured "
            "technical specification matrix (polyphony, battery, DAC, dimensions, I/O), and a "
            "production batch reservation section."
        ),
    },
    {
        "id": "p05_arch_monograph",
        "title": "Atelier Nord",
        "context": "portfolio",
        "target_template": "asymmetric_monograph",
        "brief": (
            "Design a desktop monograph and selected-works index page for Atelier Nord, an "
            "architectural practice focused on timber civic buildings and daylight studies. "
            "Include a calm header, editorial opening statement, an asymmetric featured project "
            "spread using crisp geometric inline SVG architectural elevations, a sortable-looking "
            "selected works index table (year, project, location, area, status), and studio "
            "contact details."
        ),
    },
    {
        "id": "p06_telemetry_dash",
        "title": "PulseGrid",
        "context": "telemetry",
        "target_template": "compact_telemetry",
        "brief": (
            "Design a desktop distributed edge-inference observability and cluster telemetry "
            "dashboard for PulseGrid. Include a slim top status bar (cluster selector, live "
            "region count, time window), four crisp summary metrics (p99 latency, throughput, "
            "error budget, GPU memory), an inline SVG latency distribution or time-series chart, "
            "a regional node health table, and a compact active-alerts feed."
        ),
    },
    {
        "id": "p07_botanical_studio",
        "title": "Linden House",
        "context": "studio",
        "target_template": "soft_botanical",
        "brief": (
            "Design the desktop homepage for Linden House, a ceramic and botanical tea room "
            "and weekend workshop studio. Include a welcoming navigation header, hero section "
            "with bespoke minimal inline SVG botanical/vessel artwork, a seasonal tasting menu "
            "or tea flight listing with prices and tasting notes, upcoming small-group workshop "
            "dates, and visiting hours with studio address."
        ),
    },
    {
        "id": "p08_research_journal",
        "title": "Marginalia Quarterly",
        "context": "editorial",
        "target_template": "warm_editorial_journal",
        "brief": (
            "Design a desktop long-form essay page for Marginalia Quarterly, an independent "
            "research journal on computational typography and human-computer interfaces. Include "
            "a quiet masthead, issue metadata, article headline and deck, author byline, well-set "
            "prose paragraphs with comfortable reading measure, a pull quote, an inline SVG "
            "typographic grid diagram with figure caption, numbered sidenote/footnote block, "
            "and citation footer."
        ),
    },
]

SHARED_HTML_CONSTRAINT = (
    "Output ONLY a single complete, valid, self-contained HTML5 document starting with "
    "<!DOCTYPE html> and ending with </html>. Put all CSS inside a single inline <style> tag. "
    "Do NOT load any external CDN stylesheets, scripts, fonts, or image URLs; use system font "
    "stacks and crisp inline SVG where visuals are helpful. Target a 1440x900 desktop viewport "
    "with strong visual craft, zero horizontal overflow, zero overlapping text, accessible "
    "contrast (WCAG AA >= 4.5:1 for body text), and realistic domain content (no lorem ipsum). "
    "Do NOT wrap the response in markdown explanations outside the HTML document."
)


def _strip_html_fences(raw_text: str) -> str:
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
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }
    encoded_body = json.dumps(body_payload).encode("utf-8")
    backoff_seconds = [3.0, 8.0, 18.0]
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
            with urllib.request.urlopen(http_request, timeout=90) as http_response:
                parsed = json.loads(http_response.read().decode("utf-8"))
            candidates = parsed.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Empty Gemini candidates: {str(parsed)[:240]}")
            first_candidate = candidates[0]
            finish_reason = str(first_candidate.get("finishReason", ""))
            parts = first_candidate.get("content", {}).get("parts", [])
            raw_text = "".join(str(part.get("text", "")) for part in parts)
            usage = parsed.get("usageMetadata", {})
            usage_record: dict[str, object] = {
                "model": GEMINI_MODEL,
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


def _calibrate_workspace(store: TasteStore, prompt_spec: dict[str, str]) -> dict[str, object]:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    workspace_id = f"bench_{prompt_spec['id']}"
    context = prompt_spec["context"]
    target_id = prompt_spec["target_template"]
    target_template = store.catalog_by_id[target_id]
    target_vector = np.array(
        [float(target_template["style_vector"][axis]) for axis in AXES],
        dtype=np.float64,
    )

    with store._connect() as connection:
        existing_row = connection.execute(
            "SELECT step FROM taste_profiles WHERE workspace_id = ? AND context = ?",
            (workspace_id, context),
        ).fetchone()
    existing_step = int(existing_row["step"]) if existing_row is not None else 0

    if existing_step < 6:
        for _step_number in range(6 - existing_step):
            pair = store.next_pair(workspace_id, context=context)
            option_a = pair["option_a"]
            option_b = pair["option_b"]
            vector_a = np.array([float(option_a["style_vector"][axis]) for axis in AXES], dtype=np.float64)
            vector_b = np.array([float(option_b["style_vector"][axis]) for axis in AXES], dtype=np.float64)
            distance_a = float(np.linalg.norm(vector_a - target_vector))
            distance_b = float(np.linalg.norm(vector_b - target_vector))
            winner = "a" if distance_a <= distance_b else "b"
            store.record_choice(workspace_id, str(pair["pair_id"]), winner, context=context)

    exported = store.export_brief(workspace_id, context=context)
    return {
        "workspace_id": workspace_id,
        "context": context,
        "target_template": target_id,
        "brief": exported,
    }


def _format_planish_guidance_block(brief: dict[str, object]) -> str:
    tokens = dict(brief["tokens"])
    exemplars = list(brief["exemplars"])
    primary_exemplar = dict(exemplars[0])
    secondary_exemplar = dict(exemplars[1])
    rules = list(brief["anti_slop_rules"])
    # Explicitly omit canon_references brand names so the generator gets zero brand hints.
    token_lines = [
        f"- Background: {tokens['bg']}",
        f"- Foreground text: {tokens['fg']}",
        f"- Surface/panel: {tokens['surface']}",
        f"- Accent: {tokens['accent']}",
        f"- Display font stack: {tokens['font_display']}",
        f"- Body font stack: {tokens['font_body']}",
        f"- Border radius: {tokens['radius']}",
        f"- Spacing density: {tokens['spacing']}",
    ]
    rule_lines = [f"- {rule}" for rule in rules]
    return "\n".join(
        [
            "DESIGN BRIEF & ANTI-SLOP CONSTRAINTS:",
            f"Primary aesthetic direction: {primary_exemplar['description']}",
            f"Secondary influence: {secondary_exemplar['description']}",
            "Core tokens (use these exact color/surface roles and spacing character):",
            *token_lines,
            "Anti-slop & craft constraints:",
            *rule_lines,
        ]
    )


def _build_neutral_prompt(prompt_spec: dict[str, str]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    return "\n\n".join(
        [
            prompt_spec["brief"],
            SHARED_HTML_CONSTRAINT,
        ]
    )


def _build_guided_prompt(prompt_spec: dict[str, str], brief: dict[str, object]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    guidance = _format_planish_guidance_block(brief)
    return "\n\n".join(
        [
            prompt_spec["brief"],
            guidance,
            SHARED_HTML_CONSTRAINT,
        ]
    )


def _build_refine_prompt(
    prompt_spec: dict[str, str],
    brief: dict[str, object],
    draft_html: str,
    score_record: dict[str, object],
) -> str:
    critique = dict(score_record.get("critique", {}))
    craft = dict(score_record.get("craft", {}))
    craft_repairs = list(critique.get("craft_repairs", []))
    taste_shifts = list(critique.get("taste_shifts", []))
    slop_repulsions = list(critique.get("slop_repulsions", []))
    scores = dict(score_record.get("scores", {}))

    feedback_lines = [
        f"Current render metrics: deterministic_craft={scores.get('v_det_craft', 0.0):.3f}, "
        f"findings={craft.get('n_findings', 0)}, warnings={craft.get('n_warnings', 0)}, "
        f"slop_score={scores.get('slop_density_prior', 0.0):.3f}.",
    ]
    if craft_repairs:
        feedback_lines.append("Craft repairs required:")
        feedback_lines.extend(f"- {item}" for item in craft_repairs)
    if taste_shifts:
        feedback_lines.append("Taste alignment guidance:")
        feedback_lines.extend(f"- {item}" for item in taste_shifts)
    if slop_repulsions:
        feedback_lines.append("Anti-slop adjustments required:")
        feedback_lines.extend(f"- {item}" for item in slop_repulsions)
    if not craft_repairs and not slop_repulsions:
        feedback_lines.append(
            "- Craft findings are already zero; make a restrained refinement pass improving "
            "typographic hierarchy, alignment precision, whitespace rhythm, and domain detail "
            "without adding drop shadows, extra pills, or gradients."
        )

    return "\n\n".join(
        [
            prompt_spec["brief"],
            _format_planish_guidance_block(brief),
            "CRITIQUE-REFINE PASS:\n" + "\n".join(feedback_lines),
            "EXISTING HTML DRAFT TO IMPROVE:\n```html\n" + draft_html + "\n```",
            SHARED_HTML_CONSTRAINT,
        ]
    )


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
        "400",
        "--format",
        "json",
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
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


def _html_cliche_metrics(html_path: Path) -> dict[str, float]:
    stats_vector = extract_html_structural_stats(html_path)
    raw_text = html_path.read_text(encoding="utf-8", errors="replace").lower()
    indigo_purple_hits = sum(
        1
        for color_hex in ("#6366f1", "#8b5cf6", "#a855f7", "#7c3aed", "#4f46e5")
        if color_hex in raw_text
    )
    shadow_count = len(re.findall(r"box-shadow\s*:", raw_text))
    card_count = float(stats_vector[0] * 6.0)
    badge_count = float(stats_vector[1] * 6.0)
    has_gradient = float(stats_vector[2])
    col_3_grid = float(stats_vector[3])
    centered_hero = float(stats_vector[4])
    cliche_composite = (
        has_gradient
        + col_3_grid
        + centered_hero
        + (1.0 if indigo_purple_hits > 0 else 0.0)
        + (1.0 if badge_count >= 3.0 else 0.0)
        + (1.0 if shadow_count >= 4 else 0.0)
    )
    return {
        "card_count": round(card_count, 2),
        "badge_count": round(badge_count, 2),
        "has_gradient": has_gradient,
        "col_3_grid": col_3_grid,
        "centered_hero": centered_hero,
        "indigo_purple_hits": float(indigo_purple_hits),
        "box_shadow_count": float(shadow_count),
        "cliche_composite": round(cliche_composite, 2),
    }


def _extract_raw_backbone_vector(scorer: object, png_path: Path) -> np.ndarray:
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
        ).cpu().numpy()[0]
        siglip_inputs = scorer._siglip_processor(images=[rgb_image], return_tensors="pt").to(scorer._device)
        vision_out = scorer._siglip_model.get_image_features(**siglip_inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
        siglip_features = functional.normalize(
            vision_out.float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            dim=1,
        ).cpu().numpy()[0]
    combined = np.concatenate([siglip_features, dino_features]).astype(np.float64)
    norm = float(np.linalg.norm(combined))
    return combined / max(norm, 1e-8)


def _vendi_and_pairwise_distance(matrix: np.ndarray) -> dict[str, float]:
    count = matrix.shape[0]
    if count < 2:
        return {"vendi_score": 1.0, "mean_pairwise_cosine_distance": 0.0, "min_pairwise_cosine_distance": 0.0}
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit_matrix = matrix / np.maximum(norms, 1e-8)
    similarity = unit_matrix @ unit_matrix.T
    upper_indices = np.triu_indices(count, k=1)  # house-lint-disable-line code/no-abbreviated-name -- numpy keyword
    pairwise_distances = 1.0 - similarity[upper_indices]
    normalized_kernel = similarity / float(count)
    eigenvalues = np.linalg.eigvalsh(normalized_kernel)
    positive_eigenvalues = np.clip(eigenvalues, 1e-12, None)
    positive_eigenvalues = positive_eigenvalues / float(np.sum(positive_eigenvalues))
    entropy = -float(np.sum(positive_eigenvalues * np.log(positive_eigenvalues)))
    return {
        "vendi_score": round(float(math.exp(entropy)), 4),
        "mean_pairwise_cosine_distance": round(float(np.mean(pairwise_distances)), 4),
        "min_pairwise_cosine_distance": round(float(np.min(pairwise_distances)), 4),
    }


def _paired_comparison(values_arm_b: list[float], values_arm_a: list[float]) -> dict[str, object]:
    diffs = [float(second) - float(first) for first, second in zip(values_arm_a, values_arm_b)]
    nonzero_diffs = [diff for diff in diffs if abs(diff) > 1e-9]
    wins_b = sum(1 for diff in diffs if diff > 1e-9)
    wins_a = sum(1 for diff in diffs if diff < -1e-9)
    ties = len(diffs) - wins_b - wins_a
    wilcoxon_p: float | None = None
    if len(nonzero_diffs) >= 2:
        wilcoxon_p = float(stats.wilcoxon(nonzero_diffs).pvalue)
    sign_p: float | None = None
    if (wins_b + wins_a) >= 1:
        sign_p = float(stats.binomtest(wins_b, wins_b + wins_a, 0.5).pvalue)
    return {
        "mean_arm_a": round(float(np.mean(values_arm_a)), 4),
        "mean_arm_b": round(float(np.mean(values_arm_b)), 4),
        "mean_delta_b_minus_a": round(float(np.mean(diffs)), 4),
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
        "wilcoxon_p": round(wilcoxon_p, 6) if wilcoxon_p is not None else None,
        "sign_test_p": round(sign_p, 6) if sign_p is not None else None,
    }


def _render_ballot_html(
    *,
    title: str,
    subtitle: str,
    ballot_id: str,
    items: list[dict[str, str]],
) -> str:
    # Keep ballot HTML/JS strictly free of any arm identifiers or spoilers.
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
  .page {{
    max-width: 1760px;
    margin: 0 auto;
    padding: 20px 24px 120px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
    padding-bottom: 16px;
    margin-bottom: 20px;
  }}
  .title {{ margin: 0 0 6px; font-size: 18px; font-weight: 600; color: #ffffff; }}
  .subtitle {{ margin: 0; font-size: 13px; color: #a1a1aa; line-height: 1.5; max-width: 980px; }}
  .progress {{ font-size: 13px; color: #e4e4e7; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .brief-bar {{
    background: #18181c;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 16px;
    font-size: 13px;
    line-height: 1.55;
    color: #d4d4d8;
  }}
  .brief-bar strong {{ color: #ffffff; margin-right: 8px; }}
  .compare-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    align-items: start;
  }}
  .compare-grid.flip-mode {{ grid-template-columns: 1fr; }}
  .compare-grid.flip-mode .pane[data-hidden="true"] {{ display: none; }}
  .pane {{
    background: #18181c;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 6px;
    overflow: hidden;
  }}
  .pane[data-selected="true"] {{ border-color: #ffffff; box-shadow: 0 0 0 1px #ffffff; }}
  .pane-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 12px;
    font-size: 12px;
    color: #d4d4d8;
    background: rgba(255, 255, 255, 0.03);
  }}
  .pane-body {{ overflow: auto; background: #0c0c0e; }}
  .pane-body img {{ display: block; width: 100%; height: auto; }}
  .pane-body.zoom-native img {{ width: auto; max-width: none; }}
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
  <div class="brief-bar"><strong id="item-title"></strong><span id="item-brief"></span></div>
  <div class="compare-grid" id="compare-grid">
    <div class="pane" id="pane-left">
      <div class="pane-head"><span>Option 1 (Left)</span><span id="status-left"></span></div>
      <div class="pane-body" id="body-left"><img id="img-left" alt="Left option" /></div>
    </div>
    <div class="pane" id="pane-right">
      <div class="pane-head"><span>Option 2 (Right)</span><span id="status-right"></span></div>
      <div class="pane-body" id="body-right"><img id="img-right" alt="Right option" /></div>
    </div>
  </div>
  <div class="hint">Keys: 1 Left better | 2 Right better | T Tie | Left/Right arrows Navigate | F Flip view | Z 1:1 Zoom</div>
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
  <button type="button" id="btn-flip">F: Flip</button>
  <button type="button" id="btn-zoom">Z: 1:1</button>
  <span class="sep"></span>
  <button type="button" id="btn-copy">Copy JSON</button>
  <button type="button" id="btn-export">Export JSON</button>
</nav>
<div class="toast" id="toast"></div>
<script>
const BALLOT_ID = {json.dumps(ballot_id)};
const ITEMS = {serialized_items};
const STORAGE_KEY = "vote_ballot_" + BALLOT_ID;
let currentIndex = 0;
let flipMode = false;
let flipShowingRight = false;
let zoomNative = false;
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

function saveVotes() {{
  try {{
    localStorage.setItem(STORAGE_KEY, JSON.stringify(votes));
  }} catch (_error) {{}}
}}

function buildExportPayload() {{
  return JSON.stringify({{
    ballot: BALLOT_ID,
    voted_count: Object.keys(votes).length,
    total_pairs: ITEMS.length,
    votes: votes,
    exported_at: new Date().toISOString()
  }}, null, 2);
}}

function render() {{
  const item = ITEMS[currentIndex];
  const currentVote = votes[item.id] || "";
  document.getElementById("item-title").textContent = "[" + (currentIndex + 1) + "/" + ITEMS.length + "] " + item.title;
  document.getElementById("item-brief").textContent = item.brief;
  document.getElementById("img-left").src = item.left_image;
  document.getElementById("img-right").src = item.right_image;

  const paneLeft = document.getElementById("pane-left");
  const paneRight = document.getElementById("pane-right");
  paneLeft.dataset.selected = String(currentVote === "left");
  paneRight.dataset.selected = String(currentVote === "right");
  document.getElementById("status-left").textContent = currentVote === "left" ? "PICKED" : (currentVote === "tie" ? "TIE" : "");
  document.getElementById("status-right").textContent = currentVote === "right" ? "PICKED" : (currentVote === "tie" ? "TIE" : "");

  document.getElementById("btn-left").dataset.active = String(currentVote === "left");
  document.getElementById("btn-tie").dataset.active = String(currentVote === "tie");
  document.getElementById("btn-right").dataset.active = String(currentVote === "right");
  document.getElementById("btn-flip").dataset.active = String(flipMode);
  document.getElementById("btn-zoom").dataset.active = String(zoomNative);

  const grid = document.getElementById("compare-grid");
  grid.classList.toggle("flip-mode", flipMode);
  paneLeft.dataset.hidden = String(flipMode && flipShowingRight);
  paneRight.dataset.hidden = String(flipMode && !flipShowingRight);
  document.getElementById("body-left").classList.toggle("zoom-native", zoomNative);
  document.getElementById("body-right").classList.toggle("zoom-native", zoomNative);

  const votedCount = Object.keys(votes).length;
  document.getElementById("progress-label").textContent = votedCount + " / " + ITEMS.length + " voted";
}}

function castVote(choice) {{
  const item = ITEMS[currentIndex];
  votes[item.id] = choice;
  saveVotes();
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
document.getElementById("btn-flip").addEventListener("click", () => {{
  if (!flipMode) {{
    flipMode = true;
    flipShowingRight = false;
  }} else {{
    flipShowingRight = !flipShowingRight;
  }}
  render();
}});
document.getElementById("btn-zoom").addEventListener("click", () => {{
  zoomNative = !zoomNative;
  render();
}});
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
  downloadLink.download = "votes_" + BALLOT_ID + ".json";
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
  }} else if (key === "f") {{
    document.getElementById("btn-flip").click();
  }} else if (key === "z") {{
    document.getElementById("btn-zoom").click();
  }}
}});

render();
</script>
</body>
</html>
"""


def _build_blind_ballots(
    winners_by_prompt: dict[str, dict[str, dict[str, object]]],
    active_prompts: list[dict[str, str]],
) -> dict[str, object]:
    ballot_configs = [
        {
            "ballot_id": "primary",
            "folder": BALLOT_PRIMARY_ROOT,
            "html_path": WORK_ROOT / "review.html",
            "opponent_arm": "craft_bon4",
            "seed": 42,
            "title": "Blind Design Pairwise Review (Primary)",
            "subtitle": (
                "Each pair shows two independent desktop renders from the exact same brief. "
                "Left and Right positions are randomized per prompt. Judge overall visual craft, "
                "hierarchy, typography, originality, and fitness for purpose."
            ),
        },
        {
            "ballot_id": "vs_1shot",
            "folder": BALLOT_VS_ONESHOT_ROOT,
            "html_path": WORK_ROOT / "review_vs_1shot.html",
            "opponent_arm": "blind_1shot",
            "seed": 43,
            "title": "Blind Design Pairwise Review (Comparison 2)",
            "subtitle": (
                "Randomized Left/Right pairwise comparison from identical text briefs. "
                "Pick the stronger desktop layout for each prompt, or Tie if equal."
            ),
        },
    ]

    answer_key: dict[str, dict[str, dict[str, str]]] = {}
    primary_items: list[dict[str, str]] = []

    for config in ballot_configs:
        ballot_id = str(config["ballot_id"])
        folder = Path(config["folder"])
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rng = random.Random(int(config["seed"]))
        ballot_items: list[dict[str, str]] = []
        answer_key[ballot_id] = {}

        for prompt_spec in active_prompts:
            prompt_id = prompt_spec["id"]
            opponent_arm = str(config["opponent_arm"])
            arm_pair = [
                (opponent_arm, str(winners_by_prompt[prompt_id][opponent_arm]["winner_png_path"])),
                ("planish_guided", str(winners_by_prompt[prompt_id]["planish_guided"]["winner_png_path"])),
            ]
            if rng.random() < 0.5:
                left_entry, right_entry = arm_pair[0], arm_pair[1]
            else:
                left_entry, right_entry = arm_pair[1], arm_pair[0]

            short_id = prompt_id.split("_", 1)[0]
            left_filename = f"{short_id}_left.png"
            right_filename = f"{short_id}_right.png"
            shutil.copy2(left_entry[1], folder / left_filename)
            shutil.copy2(right_entry[1], folder / right_filename)

            relative_folder = folder.name
            ballot_items.append(
                {
                    "id": prompt_id,
                    "title": prompt_spec["title"],
                    "brief": prompt_spec["brief"],
                    "left_image": f"./{relative_folder}/{left_filename}",
                    "right_image": f"./{relative_folder}/{right_filename}",
                }
            )
            answer_key[ballot_id][prompt_id] = {
                "left": left_entry[0],
                "right": right_entry[0],
            }

        ballot_html = _render_ballot_html(
            title=str(config["title"]),
            subtitle=str(config["subtitle"]),
            ballot_id=ballot_id,
            items=ballot_items,
        )
        Path(config["html_path"]).write_text(ballot_html, encoding="utf-8")
        if ballot_id == "primary":
            primary_items = ballot_items

    ANSWER_KEY_PATH.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    return {"primary_items": primary_items, "answer_key_path": str(ANSWER_KEY_PATH)}


def _build_blind_preview_sheet(primary_items: list[dict[str, str]], output_path: Path) -> None:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    if not primary_items:
        return
    preview_count = min(4, len(primary_items))
    selected = primary_items[:preview_count]
    thumb_width = 680
    thumb_height = 425
    gap = 20
    margin = 24
    row_header_height = 28
    top_header_height = 44

    sheet_width = margin * 2 + thumb_width * 2 + gap
    sheet_height = top_header_height + margin + preview_count * (row_header_height + thumb_height + gap)
    canvas = Image.new("RGB", (sheet_width, sheet_height), (17, 17, 20))
    drawer = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    drawer.text(
        (margin, 14),
        "Phase 3B Blind Preview (Randomized Left vs Right - Labels Hidden)",
        fill=(244, 244, 245),
        font=font,
    )

    cursor_y = top_header_height
    for item in selected:
        left_path = WORK_ROOT / item["left_image"].lstrip("./")
        right_path = WORK_ROOT / item["right_image"].lstrip("./")
        drawer.text(
            (margin, cursor_y + 6),
            f"{item['title']}  |  Option 1 (Left)",
            fill=(212, 212, 216),
            font=font,
        )
        drawer.text(
            (margin + thumb_width + gap, cursor_y + 6),
            f"{item['title']}  |  Option 2 (Right)",
            fill=(212, 212, 216),
            font=font,
        )
        cursor_y += row_header_height

        for column_offset, png_path in ((0, left_path), (thumb_width + gap, right_path)):
            with Image.open(png_path) as raw_image:
                cropped = raw_image.convert("RGB")
                aspect_height = int(cropped.width * (thumb_height / thumb_width))
                if cropped.height > aspect_height:
                    cropped = cropped.crop((0, 0, cropped.width, aspect_height))
                resized = cropped.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            canvas.paste(resized, (margin + column_offset, cursor_y))
            drawer.rectangle(
                [
                    margin + column_offset,
                    cursor_y,
                    margin + column_offset + thumb_width - 1,
                    cursor_y + thumb_height - 1,
                ],
                outline=(63, 63, 70),
                width=1,
            )
        cursor_y += thumb_height + gap

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def _score_exported_votes(votes_path: Path) -> None:
    if not ANSWER_KEY_PATH.is_file():
        raise FileNotFoundError(f"Answer key not found: {ANSWER_KEY_PATH}")
    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
    votes_payload = json.loads(votes_path.read_text(encoding="utf-8"))
    ballot_id = str(votes_payload.get("ballot", "primary"))
    if ballot_id not in answer_key:
        raise ValueError(f"Unknown ballot id in votes file: {ballot_id}")
    mapping = answer_key[ballot_id]
    votes = dict(votes_payload.get("votes", {}))

    wins_planish = 0
    wins_opponent = 0
    ties = 0
    opponent_name = "craft_bon4" if ballot_id == "primary" else "blind_1shot"
    per_prompt_rows: list[dict[str, str]] = []

    for prompt_id, sides in mapping.items():
        choice = str(votes.get(prompt_id, "")).lower()
        if not choice:
            continue
        if choice == "tie":
            winner_arm = "tie"
            ties += 1
        elif choice in ("left", "right"):
            winner_arm = str(sides[choice])
            if winner_arm == "planish_guided":
                wins_planish += 1
            else:
                wins_opponent += 1
        else:
            continue
        per_prompt_rows.append({"prompt_id": prompt_id, "vote": choice, "winner": winner_arm})

    decisive = wins_planish + wins_opponent
    binomial_p = float(stats.binomtest(wins_planish, decisive, 0.5).pvalue) if decisive > 0 else 1.0
    win_rate = (wins_planish / decisive) if decisive > 0 else 0.0

    summary = {
        "ballot": ballot_id,
        "opponent": opponent_name,
        "voted_pairs": len(per_prompt_rows),
        "wins_planish_guided": wins_planish,
        "wins_opponent": wins_opponent,
        "ties": ties,
        "decisive_win_rate_planish": round(win_rate, 4),
        "two_sided_binomial_p": round(binomial_p, 6),
        "details": per_prompt_rows,
    }
    print(json.dumps(summary, indent=2))


def _evaluate_candidate_with_planish(
    store: TasteStore,
    workspace_id: str,
    context: str,
    html_path: Path,
    loupe_bin: str,
) -> dict[str, object]:
    record = store.score_render(
        workspace_id,
        str(html_path),
        context=context,
        loupe_bin=loupe_bin,
        use_neural=True,
    )
    if "error" in record:
        raise RuntimeError(f"score_render failed for {html_path.name}: {record['error']}")
    return record


def _pick_winner_by_vdet(entries: list[dict[str, object]]) -> dict[str, object]:
    ordered = sorted(
        entries,
        key=lambda item: (
            float(item["loupe"]["craft"]["v_det"]),
            -int(item["loupe"]["craft"]["n_findings"]),
            -int(item["sample_index"]),
        ),
        reverse=True,
    )
    return ordered[0]


def _pick_winner_by_monotonic(entries: list[dict[str, object]]) -> dict[str, object]:
    ordered = sorted(
        entries,
        key=lambda item: (
            float(item["planish"]["scores"]["total_monotonic"]),
            float(item["planish"]["scores"]["v_det_craft"]),
            -int(item["order_index"]),
        ),
        reverse=True,
    )
    return ordered[0]


def _run_benchmark(selected_prompt_ids: list[str] | None) -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required in environment.")
    loupe_bin = os.environ.get("LOUPE_BIN", "").strip()
    loupe_command = _resolve_loupe_command()

    active_prompts = [
        prompt_spec
        for prompt_spec in PROMPTS
        if selected_prompt_ids is None or prompt_spec["id"] in selected_prompt_ids
    ]
    if not active_prompts:
        raise ValueError("No matching prompts selected.")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    store = TasteStore(db_path=STATE_DB_PATH)
    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load checkpoints.")

    # Step 1: Calibrate isolated workspace per prompt via 6 real choices.
    calibrations: dict[str, dict[str, object]] = {}
    for prompt_spec in active_prompts:
        calibrations[prompt_spec["id"]] = _calibrate_workspace(store, prompt_spec)

    # Step 2: Generate A1/A2 (neutral N=4) and B R1 (planish-brief N=4) in parallel.
    usage_records: list[dict[str, object]] = []
    generation_jobs: list[tuple[str, str, str, Path, Path, float]] = []
    prompt_text_lookup: dict[tuple[str, str], str] = {}
    for prompt_spec in active_prompts:
        prompt_id = prompt_spec["id"]
        prompt_text_lookup[(prompt_id, "neutral")] = _build_neutral_prompt(prompt_spec)
        prompt_text_lookup[(prompt_id, "planish")] = _build_guided_prompt(
            prompt_spec,
            calibrations[prompt_id]["brief"],
        )
        for sample_index in range(CANDIDATE_COUNT):
            generation_jobs.append(
                (
                    prompt_id,
                    "neutral",
                    f"k{sample_index}",
                    PAGES_ROOT / prompt_id / f"neutral_k{sample_index}.html",
                    USAGE_ROOT / prompt_id / f"neutral_k{sample_index}.json",
                    CANDIDATE_TEMPERATURE,
                )
            )
            generation_jobs.append(
                (
                    prompt_id,
                    "planish",
                    f"r1_k{sample_index}",
                    PAGES_ROOT / prompt_id / f"planish_r1_k{sample_index}.html",
                    USAGE_ROOT / prompt_id / f"planish_r1_k{sample_index}.json",
                    CANDIDATE_TEMPERATURE,
                )
            )

    print(f"[phase3b] Generating up to {len(generation_jobs)} round-1 HTML candidates via {GEMINI_MODEL}...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {}
        for prompt_id, arm_label, tag, html_path, usage_path, temperature in generation_jobs:
            future = executor.submit(
                _generate_cached_html,
                prompt_text=prompt_text_lookup[(prompt_id, arm_label)],
                html_out_path=html_path,
                usage_out_path=usage_path,
                temperature=temperature,
                api_key=api_key,
            )
            future_map[future] = (prompt_id, arm_label, tag)
        for future in as_completed(future_map):
            prompt_id, arm_label, tag = future_map[future]
            usage_record = future.result()
            usage_record["prompt_id"] = prompt_id
            usage_record["arm"] = arm_label
            usage_record["tag"] = tag
            usage_records.append(usage_record)
            print(
                f"  gen {prompt_id} {arm_label}/{tag}: "
                f"{usage_record['bytes']} B, tokens={usage_record['total_tokens']}"
            )

    # Step 3: Score neutral candidates with loupe V_det; score Arm B R1 with planish CUDA dual checkpoints.
    neutral_candidates: dict[str, list[dict[str, object]]] = {}
    planish_candidates: dict[str, list[dict[str, object]]] = {}
    for prompt_spec in active_prompts:
        prompt_id = prompt_spec["id"]
        workspace_id = str(calibrations[prompt_id]["workspace_id"])
        context = prompt_spec["context"]
        neutral_list: list[dict[str, object]] = []
        planish_list: list[dict[str, object]] = []
        for sample_index in range(CANDIDATE_COUNT):
            neutral_html = PAGES_ROOT / prompt_id / f"neutral_k{sample_index}.html"
            neutral_loupe = _capture_loupe_vdet_and_png(
                neutral_html,
                PROOFS_ROOT / prompt_id / f"neutral_k{sample_index}",
                loupe_command,
            )
            neutral_list.append(
                {
                    "sample_index": sample_index,
                    "html_path": str(neutral_html),
                    "loupe": neutral_loupe,
                }
            )
            planish_html = PAGES_ROOT / prompt_id / f"planish_r1_k{sample_index}.html"
            planish_score = _evaluate_candidate_with_planish(
                store,
                workspace_id,
                context,
                planish_html,
                loupe_bin,
            )
            planish_list.append(
                {
                    "sample_index": sample_index,
                    "order_index": sample_index,
                    "tag": f"r1_k{sample_index}",
                    "html_path": str(planish_html),
                    "planish": planish_score,
                }
            )
        neutral_candidates[prompt_id] = neutral_list
        planish_candidates[prompt_id] = planish_list
        print(
            f"  scored {prompt_id}: neutral_vdet={[round(item['loupe']['craft']['v_det'], 3) for item in neutral_list]} "
            f"| planish_r1={[round(item['planish']['scores']['total_monotonic'], 3) for item in planish_list]}"
        )

    # Step 4: Arm B single bounded Critique-Refine pass per prompt.
    refine_jobs: list[tuple[str, str, Path, Path]] = []
    r1_best_by_prompt: dict[str, dict[str, object]] = {}
    for prompt_spec in active_prompts:
        prompt_id = prompt_spec["id"]
        r1_best = _pick_winner_by_monotonic(planish_candidates[prompt_id])
        r1_best_by_prompt[prompt_id] = r1_best
        draft_html = Path(str(r1_best["html_path"])).read_text(encoding="utf-8", errors="replace")
        refine_prompt = _build_refine_prompt(
            prompt_spec,
            calibrations[prompt_id]["brief"],
            draft_html,
            r1_best["planish"],
        )
        refine_jobs.append(
            (
                prompt_id,
                refine_prompt,
                PAGES_ROOT / prompt_id / "planish_r2_refined.html",
                USAGE_ROOT / prompt_id / "planish_r2_refined.json",
            )
        )

    print(f"[phase3b] Running {len(refine_jobs)} bounded critique-refine passes...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        refine_futures = {
            executor.submit(
                _generate_cached_html,
                prompt_text=refine_prompt,
                html_out_path=html_path,
                usage_out_path=usage_path,
                temperature=REFINE_TEMPERATURE,
                api_key=api_key,
            ): prompt_id
            for prompt_id, refine_prompt, html_path, usage_path in refine_jobs
        }
        for future in as_completed(refine_futures):
            prompt_id = refine_futures[future]
            usage_record = future.result()
            usage_record["prompt_id"] = prompt_id
            usage_record["arm"] = "planish"
            usage_record["tag"] = "r2_refined"
            usage_records.append(usage_record)
            print(f"  refine {prompt_id}: {usage_record['bytes']} B, tokens={usage_record['total_tokens']}")

    # Step 5: Score refined drafts, select final winners, persist winner PNGs, and compute full metrics.
    winners_by_prompt: dict[str, dict[str, dict[str, object]]] = {}
    backbone_vectors_by_arm: dict[str, list[np.ndarray]] = {
        "blind_1shot": [],
        "craft_bon4": [],
        "planish_guided": [],
    }
    style_vectors_by_arm: dict[str, list[np.ndarray]] = {
        "blind_1shot": [],
        "craft_bon4": [],
        "planish_guided": [],
    }

    blank_count = 0
    device_seen = ""
    human_taste_flags: list[bool] = []

    for prompt_spec in active_prompts:
        prompt_id = prompt_spec["id"]
        workspace_id = str(calibrations[prompt_id]["workspace_id"])
        context = prompt_spec["context"]

        r2_html = PAGES_ROOT / prompt_id / "planish_r2_refined.html"
        r2_score = _evaluate_candidate_with_planish(store, workspace_id, context, r2_html, loupe_bin)
        planish_candidates[prompt_id].append(
            {
                "sample_index": CANDIDATE_COUNT,
                "order_index": CANDIDATE_COUNT,
                "tag": "r2_refined",
                "html_path": str(r2_html),
                "planish": r2_score,
            }
        )

        winner_a1 = neutral_candidates[prompt_id][0]
        winner_a2 = _pick_winner_by_vdet(neutral_candidates[prompt_id])
        winner_b = _pick_winner_by_monotonic(planish_candidates[prompt_id])

        arm_entries = {
            "blind_1shot": {"html_path": str(winner_a1["html_path"]), "selected_tag": "k0"},
            "craft_bon4": {
                "html_path": str(winner_a2["html_path"]),
                "selected_tag": f"k{winner_a2['sample_index']}",
            },
            "planish_guided": {
                "html_path": str(winner_b["html_path"]),
                "selected_tag": str(winner_b["tag"]),
            },
        }

        prompt_winners: dict[str, dict[str, object]] = {}
        for arm_name, arm_meta in arm_entries.items():
            html_path = Path(arm_meta["html_path"])
            winner_proof_folder = WINNER_PROOFS_ROOT / prompt_id / arm_name
            loupe_report = _capture_loupe_vdet_and_png(html_path, winner_proof_folder, loupe_command)
            if bool(loupe_report["is_blank"]):
                blank_count += 1
            png_path = Path(str(loupe_report["png_path"]))
            planish_score = _evaluate_candidate_with_planish(store, workspace_id, context, html_path, loupe_bin)
            neural_meta = dict(planish_score.get("neural", {}))
            device_seen = str(neural_meta.get("device", device_seen))
            human_taste_flags.append(bool(neural_meta.get("human_taste_loaded", False)))

            scorer_full = scorer.score_image(png_path, html_path=html_path)
            raw_backbone = _extract_raw_backbone_vector(scorer, png_path)
            style_vector = np.asarray(scorer_full["style_embedding"], dtype=np.float64)
            backbone_vectors_by_arm[arm_name].append(raw_backbone)
            style_vectors_by_arm[arm_name].append(style_vector)

            cliches = _html_cliche_metrics(html_path)
            prompt_winners[arm_name] = {
                "selected_tag": arm_meta["selected_tag"],
                "html_path": str(html_path),
                "winner_png_path": str(png_path),
                "rgb_std": loupe_report["rgb_std"],
                "is_blank": loupe_report["is_blank"],
                "v_det": round(float(loupe_report["craft"]["v_det"]), 4),
                "n_findings": int(loupe_report["craft"]["n_findings"]),
                "n_warnings": int(loupe_report["craft"]["n_warnings"]),
                "passed_loupe": bool(loupe_report["craft"]["passed"]),
                "craft_pred": float(neural_meta.get("craft_pred", 0.0)),
                "slop_prob": float(neural_meta.get("slop_prob", 0.0)),
                "u_taste_proxy": float(planish_score["scores"]["u_taste_proxy"]),
                "u_maya_anti_slop": float(planish_score["scores"]["u_maya_anti_slop"]),
                "total_monotonic": float(planish_score["scores"]["total_monotonic"]),
                "taste_target_source": str(neural_meta.get("taste_target_source", "")),
                "cliches": cliches,
            }
        winners_by_prompt[prompt_id] = prompt_winners

    # Step 6: Aggregate objective metrics, diversity, paired stats, and token usage.
    total_prompt_tokens = sum(int(record["prompt_tokens"]) for record in usage_records)
    total_completion_tokens = sum(int(record["completion_tokens"]) for record in usage_records)
    total_thoughts_tokens = sum(int(record.get("thoughts_tokens", 0)) for record in usage_records)

    arm_summaries: dict[str, dict[str, object]] = {}
    for arm_name in ("blind_1shot", "craft_bon4", "planish_guided"):
        rows = [winners_by_prompt[prompt_spec["id"]][arm_name] for prompt_spec in active_prompts]
        backbone_matrix = np.vstack(backbone_vectors_by_arm[arm_name])
        style_matrix = np.vstack(style_vectors_by_arm[arm_name])
        arm_summaries[arm_name] = {
            "count": len(rows),
            "loupe_pass_rate": round(sum(1 for row in rows if row["passed_loupe"]) / len(rows), 4),
            "mean_v_det": round(float(np.mean([row["v_det"] for row in rows])), 4),
            "mean_n_findings": round(float(np.mean([row["n_findings"] for row in rows])), 4),
            "mean_cliche_composite": round(
                float(np.mean([row["cliches"]["cliche_composite"] for row in rows])), 4
            ),
            "mean_box_shadows": round(
                float(np.mean([row["cliches"]["box_shadow_count"] for row in rows])), 4
            ),
            "mean_has_gradient": round(
                float(np.mean([row["cliches"]["has_gradient"] for row in rows])), 4
            ),
            "mean_craft_pred": round(float(np.mean([row["craft_pred"] for row in rows])), 4),
            "mean_slop_prob": round(float(np.mean([row["slop_prob"] for row in rows])), 4),
            "mean_u_taste_proxy": round(float(np.mean([row["u_taste_proxy"] for row in rows])), 4),
            "mean_total_monotonic": round(float(np.mean([row["total_monotonic"] for row in rows])), 4),
            "diversity_raw_siglip_dinov2": _vendi_and_pairwise_distance(backbone_matrix),
            "diversity_planish_style_32d": _vendi_and_pairwise_distance(style_matrix),
        }

    def _collect(arm_name: str, field_name: str) -> list[float]:
        values: list[float] = []
        for prompt_spec in active_prompts:
            row = winners_by_prompt[prompt_spec["id"]][arm_name]
            if field_name == "cliche_composite":
                values.append(float(row["cliches"]["cliche_composite"]))
            else:
                values.append(float(row[field_name]))
        return values

    comparisons: dict[str, dict[str, dict[str, object]]] = {}
    for comparison_label, opponent_arm in (("b_vs_a1_1shot", "blind_1shot"), ("b_vs_a2_craft_bon4", "craft_bon4")):
        comparisons[comparison_label] = {
            "external_v_det": _paired_comparison(_collect("planish_guided", "v_det"), _collect(opponent_arm, "v_det")),
            "external_n_findings": _paired_comparison(
                _collect("planish_guided", "n_findings"),
                _collect(opponent_arm, "n_findings"),
            ),
            "external_cliche_composite": _paired_comparison(
                _collect("planish_guided", "cliche_composite"),
                _collect(opponent_arm, "cliche_composite"),
            ),
            "in_loop_slop_prob": _paired_comparison(
                _collect("planish_guided", "slop_prob"),
                _collect(opponent_arm, "slop_prob"),
            ),
            "in_loop_u_taste_proxy": _paired_comparison(
                _collect("planish_guided", "u_taste_proxy"),
                _collect(opponent_arm, "u_taste_proxy"),
            ),
            "in_loop_total_monotonic": _paired_comparison(
                _collect("planish_guided", "total_monotonic"),
                _collect(opponent_arm, "total_monotonic"),
            ),
        }

    refine_improved_count = sum(
        1
        for prompt_spec in active_prompts
        if winners_by_prompt[prompt_spec["id"]]["planish_guided"]["selected_tag"] == "r2_refined"
    )

    ballot_meta = _build_blind_ballots(winners_by_prompt, active_prompts)
    if selected_prompt_ids is None:
        _build_blind_preview_sheet(ballot_meta["primary_items"], DEFAULT_PREVIEW_PATH)

    public_prompt_rows: dict[str, dict[str, dict[str, object]]] = {}
    for prompt_spec in active_prompts:
        prompt_id = prompt_spec["id"]
        public_prompt_rows[prompt_id] = {}
        for arm_name, row in winners_by_prompt[prompt_id].items():
            # Omit absolute local paths from committed research results JSON.
            public_prompt_rows[prompt_id][arm_name] = {
                key: value
                for key, value in row.items()
                if key not in ("html_path", "winner_png_path")
            }

    scorecard = {
        "benchmark": "phase3b_blind_ab",
        "generator_model": GEMINI_MODEL,
        "prompts_count": len(active_prompts),
        "candidates_per_arm": CANDIDATE_COUNT,
        "device": device_seen,
        "human_taste_loaded_all": bool(all(human_taste_flags)) if human_taste_flags else False,
        "blank_winner_renders": blank_count,
        "refine_selected_count": refine_improved_count,
        "usage": {
            "total_calls": len(usage_records),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "thoughts_tokens": total_thoughts_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens + total_thoughts_tokens,
            "pricing_note": f"Measured token counts on Google AI Studio standard tier ({GEMINI_MODEL})",
        },
        "arm_summaries": arm_summaries,
        "paired_comparisons": comparisons,
        "per_prompt": public_prompt_rows,
        "blind_ballots": {
            "primary_relative_path": "data/phase3b_blind_ab/review.html",
            "secondary_relative_path": "data/phase3b_blind_ab/review_vs_1shot.html",
            "human_votes_status": "pending",
        },
    }

    if selected_prompt_ids is None:
        SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n[phase3b] SUMMARY:")
    print(
        f"  device={device_seen} human_taste_loaded_all={scorecard['human_taste_loaded_all']} "
        f"blank_winners={blank_count} refine_won={refine_improved_count}/{len(active_prompts)}"
    )
    print(
        f"  tokens: in={total_prompt_tokens} out={total_completion_tokens} "
        f"thoughts={total_thoughts_tokens} total={total_prompt_tokens + total_completion_tokens + total_thoughts_tokens}"
    )
    for arm_name, summary in arm_summaries.items():
        print(
            f"  {arm_name:14s} | pass={summary['loupe_pass_rate']:.2f} v_det={summary['mean_v_det']:.3f} "
            f"findings={summary['mean_n_findings']:.2f} cliche={summary['mean_cliche_composite']:.2f} "
            f"slop={summary['mean_slop_prob']:.3f} taste={summary['mean_u_taste_proxy']:.3f} "
            f"total={summary['mean_total_monotonic']:.3f} "
            f"vendi_raw={summary['diversity_raw_siglip_dinov2']['vendi_score']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B unbiased double-blind A/B benchmark.")
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Optional subset of prompt IDs (for smoke testing).",
    )
    parser.add_argument(
        "--score-votes",
        type=Path,
        default=None,
        help="Path to exported votes JSON to unblind and compute binomial p-value.",
    )
    arguments = parser.parse_args()
    if arguments.score_votes is not None:
        _score_exported_votes(arguments.score_votes)
        return
    _run_benchmark(arguments.prompts)


if __name__ == "__main__":
    main()
