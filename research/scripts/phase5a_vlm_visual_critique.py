"""Phase 5A: Multimodal VLM Visual-Diff Critique-Refine on Frontier Rebuilds.

Reuses Phase 4B's cached Arm A (`helium_craft_bon4`) and Phase 4C's `r1_best`
renders + DOM tokens (`zero` wasted round-1 calls). Runs two 4-site visual
critique tracks using multimodal `gemini-4-helium` (`inlineData` `image/png`):

1. `vlm_self_visual` (4 calls, 100% fair, ZERO target screenshot leaked):
   Model inspects ONLY its own rendered `desktop-light.png` alongside `loupe`
   findings, `audit_ui_slop` report, DOM tokens, and HTML draft.
2. `vlm_ref_visual` (4 calls, upper-bound reference-visual mode):
   Model inspects Image 1 = Target `M_canon` PNG and Image 2 = its own rendered
   `desktop-light.png` to close visual layout/hierarchy/rhythm gaps without
   copying brand names or logos.

Builds a spoiler-free double-blind ballot comparing `helium_craft_bon4` vs
`vlm_self_visual` plus 4 three-panel PNGs for instant chat voting.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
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
PHASE4C_ROOT = REPO_ROOT / "data" / "phase4c_dom_rebuild"
PHASE4C_SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase4c_dom_rebuild.json"

WORK_ROOT = REPO_ROOT / "data" / "phase5a_vlm_visual"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
BALLOT_PRIMARY_ROOT = WORK_ROOT / "ballot_primary"
ANSWER_KEY_PATH = WORK_ROOT / "answer_key.json"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase5a_vlm_visual.json"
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
            "product roadmap workspace for high-velocity engineering teams."
        ),
    },
    {
        "id": "teenage_engineering",
        "short_id": "s02",
        "label": "Teenage Engineering",
        "domain": "teenage.engineering",
        "brief": (
            "Design a desktop showcase page for Klangwerk, an industrial audio hardware studio "
            "building portable field synthesizers, wireless studio monitors, and modular mixers."
        ),
    },
    {
        "id": "rauno",
        "short_id": "s03",
        "label": "Rauno Freiberg",
        "domain": "rauno.me",
        "brief": (
            "Design a desktop personal portfolio and interaction craft archive for Soren Lind, "
            "an independent design engineer focused on tactile interfaces and motion precision."
        ),
    },
    {
        "id": "stripe",
        "short_id": "s04",
        "label": "Stripe",
        "domain": "stripe.com",
        "brief": (
            "Design a desktop landing page for Meridian Pay, a global financial infrastructure "
            "and developer payments platform."
        ),
    },
]

SHARED_HTML_CONSTRAINT = (
    "Output ONLY a single complete, valid, self-contained HTML5 document starting with "
    "<!DOCTYPE html> and ending with </html>. Put all CSS inside a single inline <style> tag. "
    "You MAY load 1 or 2 real webfont families from https://fonts.googleapis.com/css2?... "
    "with clean system fallback stacks. Do NOT load external image URLs or JS CDNs; use crisp "
    "inline SVG and CSS only. Target a 1440x900 desktop viewport, zero horizontal overflow, "
    "zero overlapping text, WCAG AA contrast (>= 4.5:1 body), zero eyebrows/kickers, zero "
    "decorative pills/chips/pulsing dots, and concise copy."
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


def _gemini_multimodal_request(
    prompt_text: str,
    image_paths: list[Path],
    *,
    max_output_tokens: int,
    api_key: str,
) -> tuple[str, dict[str, object]]:
    parts_payload: list[dict[str, object]] = [{"text": prompt_text}]
    for image_path in image_paths:
        parts_payload.append(
            {
                "inlineData": {
                    "mimeType": "image/png",
                    "data": _encode_png_base64(image_path),
                }
            }
        )
    body_payload = {
        "contents": [{"role": "user", "parts": parts_payload}],
        "generationConfig": {
            "temperature": REFINE_TEMPERATURE,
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
            with urllib.request.urlopen(http_request, timeout=200) as http_response:
                parsed = json.loads(http_response.read().decode("utf-8"))
            candidates = parsed.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Empty Gemini candidates: {str(parsed)[:240]}")
            first_candidate = candidates[0]
            finish_reason = str(first_candidate.get("finishReason", ""))
            response_parts = first_candidate.get("content", {}).get("parts", [])
            raw_text = "".join(
                str(part.get("text", ""))
                for part in response_parts
                if not part.get("thought", False)
            )
            usage = parsed.get("usageMetadata", {})
            return raw_text, {
                "model": GEMINI_MODEL,
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
                "total_tokens": int(usage.get("totalTokenCount", 0)),
                "finish_reason": finish_reason,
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


def _generate_cached_visual(
    *,
    prompt_text: str,
    image_paths: list[Path],
    html_out_path: Path,
    usage_out_path: Path,
    api_key: str,
) -> dict[str, object]:
    if html_out_path.is_file() and html_out_path.stat().st_size > 200 and usage_out_path.is_file():
        return json.loads(usage_out_path.read_text(encoding="utf-8"))

    html_out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text, usage_record = _gemini_multimodal_request(
        prompt_text,
        image_paths,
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
        retry_text, retry_usage = _gemini_multimodal_request(
            prompt_text + "\nKeep CSS concise so the full HTML finishes cleanly before </html>.",
            image_paths,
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
        "images_sent": len(image_paths),
        "prompt_tokens": cumulative_prompt,
        "completion_tokens": cumulative_completion,
        "thoughts_tokens": cumulative_thoughts,
        "total_tokens": cumulative_prompt + cumulative_completion + cumulative_thoughts,
        "finish_reason": usage_record["finish_reason"],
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


def _capture_loupe(html_path: Path, proof_folder: Path, loupe_command: list[str]) -> dict[str, object]:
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
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    raw_stdout = completed.stdout.strip()
    if not raw_stdout:
        raise RuntimeError(f"loupe returned empty stdout for {html_path.name}: {completed.stderr[:220]}")
    payload = json.loads(raw_stdout)
    craft = compute_loupe_vdet(payload)
    with Image.open(png_path) as opened_image:
        rgb_std = float(np.std(np.asarray(opened_image.convert("RGB"), dtype=np.float32)))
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


def _score_render_metrics(
    scorer: object,
    png_path: Path,
    html_path: Path,
    loupe_craft: dict[str, object],
    target_word_budget: int,
    vectors: dict[str, np.ndarray],
) -> dict[str, object]:
    neural = scorer.score_image(png_path, html_path=html_path)
    cand_taste = np.asarray(neural["taste_embedding"], dtype=np.float64)
    cand_taste = cand_taste / max(float(np.linalg.norm(cand_taste)), 1e-8)
    cand_style = np.asarray(neural["style_embedding"], dtype=np.float64)
    cand_style = cand_style / max(float(np.linalg.norm(cand_style)), 1e-8)
    with Image.open(png_path) as opened_image:
        cand_palette = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
    taste_sim = float(np.clip(0.5 * (1.0 + float(np.dot(cand_taste, vectors["taste"]))), 0.0, 1.0))
    style_sim = float(np.clip(0.5 * (1.0 + float(np.dot(cand_style, vectors["style"]))), 0.0, 1.0))
    palette_l1 = float(np.mean(np.abs(cand_palette - vectors["palette"])))
    palette_sim = float(max(0.0, 1.0 - palette_l1 * 2.5))
    ref_align = float(0.40 * taste_sim + 0.40 * style_sim + 0.20 * palette_sim)

    cand_siglip, cand_dino = _extract_raw_backbone_pair(scorer, png_path)
    raw_sig = float(np.dot(cand_siglip, vectors["siglip_raw"]))
    raw_dino = float(np.dot(cand_dino, vectors["dino_raw"]))
    anti_slop = audit_ui_slop(
        html_path.read_text(encoding="utf-8", errors="replace"),
        max_words=target_word_budget,
        max_eyebrows=0,
        max_chips=1,
    )
    counts = dict(anti_slop["counts"])
    return {
        "v_det": round(float(loupe_craft["v_det"]), 4),
        "n_findings": int(loupe_craft["n_findings"]),
        "passed_loupe": bool(loupe_craft["passed"]),
        "finding_counts": dict(loupe_craft["finding_counts"]),
        "taste_sim": round(taste_sim, 4),
        "style_sim": round(style_sim, 4),
        "palette_l1_to_ref": round(palette_l1, 4),
        "ref_align_score": round(ref_align, 4),
        "raw_siglip_cos_to_ref": round(raw_sig, 4),
        "raw_dinov2_wire_cos_to_ref": round(raw_dino, 4),
        "raw_combined_cos_to_ref": round(0.5 * (raw_sig + raw_dino), 4),
        "ui_slop_penalty": float(anti_slop["ui_slop_penalty"]),
        "word_count": int(counts["word_count"]),
        "eyebrow_count": int(counts["eyebrow_count"]),
        "chip_count": int(counts["chip_count"]),
    }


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
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 20px; padding-bottom: 16px; margin-bottom: 16px; }}
  .title {{ margin: 0 0 6px; font-size: 18px; font-weight: 600; color: #ffffff; }}
  .subtitle {{ margin: 0; font-size: 13px; color: #a1a1aa; line-height: 1.5; max-width: 64ch; }}
  .progress {{ font-size: 13px; color: #e4e4e7; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .ref-block {{ background: #18181c; border: 1px solid rgba(255,255,255,0.14); border-radius: 6px; overflow: hidden; margin: 0 auto 18px; max-width: 920px; }}
  .ref-head, .pane-head {{ display: flex; justify-content: space-between; align-items: center; padding: 12px 16px; font-size: 12px; color: #d4d4d8; background: rgba(255,255,255,0.03); }}
  .ref-block img, .pane-body img {{ display: block; width: 100%; height: auto; }}
  .compare-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
  .pane {{ background: #18181c; border: 1px solid rgba(255,255,255,0.14); border-radius: 6px; overflow: hidden; }}
  .pane[data-selected="true"] {{ border-color: #ffffff; box-shadow: 0 0 0 1px #ffffff; }}
  .pane-body {{ overflow: auto; background: #0c0c0e; }}
  .dock {{ position: fixed; left: 50%; bottom: 20px; transform: translateX(-50%); display: flex; align-items: center; gap: 6px; padding: 6px; border-radius: 999px; background: rgba(17,17,20,0.94); border: 1px solid rgba(255,255,255,0.14); box-shadow: 0 12px 32px rgba(0,0,0,0.55); backdrop-filter: blur(12px); z-index: 20; }}
  .dock button {{ height: 34px; padding: 0 14px; border-radius: 999px; border: 0; background: transparent; color: #d4d4d8; font-size: 13px; font-weight: 500; cursor: pointer; white-space: nowrap; }}
  .dock button:hover {{ background: rgba(255,255,255,0.10); color: #ffffff; }}
  .dock button[data-active="true"] {{ background: #ffffff; color: #111114; }}
  .dock .sep {{ width: 1px; height: 18px; background: rgba(255,255,255,0.16); margin: 0 2px; }}
  .hint {{ margin-top: 12px; font-size: 12px; color: #a1a1aa; text-align: center; }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div><h1 class="title">{html.escape(title)}</h1><p class="subtitle">{html.escape(subtitle)}</p></div>
    <div class="progress" id="progress-label">0 / 0 voted</div>
  </div>
  <div class="ref-block"><div class="ref-head"><span id="ref-title">Target Reference</span><span id="ref-domain"></span></div><img id="img-ref" alt="Target reference website" /></div>
  <div class="compare-grid">
    <div class="pane" id="pane-left"><div class="pane-head"><span>Option 1 (Left)</span><span id="status-left"></span></div><div class="pane-body"><img id="img-left" alt="Left candidate" /></div></div>
    <div class="pane" id="pane-right"><div class="pane-head"><span>Option 2 (Right)</span><span id="status-right"></span></div><div class="pane-body"><img id="img-right" alt="Right candidate" /></div></div>
  </div>
  <div class="hint">Keys: 1 Left better | 2 Right better | T Tie | Left/Right arrows Navigate</div>
</div>
<nav class="dock" aria-label="Voting controls">
  <button type="button" id="btn-prev">Prev</button><span class="sep"></span>
  <button type="button" id="btn-left">1: Left</button><button type="button" id="btn-tie">T: Tie</button><button type="button" id="btn-right">2: Right</button>
  <span class="sep"></span><button type="button" id="btn-next">Next</button><span class="sep"></span><button type="button" id="btn-export">Export JSON</button>
</nav>
<script>
const ITEMS = {serialized_items};
const STORAGE_KEY = "vote_ballot_phase5a_vlm_visual";
let currentIndex = 0; let votes = {{}};
try {{ votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}") || {{}}; }} catch (_error) {{ votes = {{}}; }}
function render() {{
  const item = ITEMS[currentIndex]; const v = votes[item.id] || "";
  document.getElementById("ref-title").textContent = "[" + (currentIndex + 1) + "/" + ITEMS.length + "] Target Reference: " + item.label;
  document.getElementById("ref-domain").textContent = item.domain;
  document.getElementById("img-ref").src = item.ref_image;
  document.getElementById("img-left").src = item.left_image;
  document.getElementById("img-right").src = item.right_image;
  document.getElementById("pane-left").dataset.selected = String(v === "left");
  document.getElementById("pane-right").dataset.selected = String(v === "right");
  document.getElementById("status-left").textContent = v === "left" ? "PICKED" : (v === "tie" ? "TIE" : "");
  document.getElementById("status-right").textContent = v === "right" ? "PICKED" : (v === "tie" ? "TIE" : "");
  document.getElementById("btn-left").dataset.active = String(v === "left");
  document.getElementById("btn-tie").dataset.active = String(v === "tie");
  document.getElementById("btn-right").dataset.active = String(v === "right");
  document.getElementById("progress-label").textContent = Object.keys(votes).length + " / " + ITEMS.length + " voted";
}}
function castVote(c) {{ votes[ITEMS[currentIndex].id] = c; try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(votes)); }} catch (_error) {{}} render(); if (currentIndex < ITEMS.length - 1) setTimeout(() => {{ currentIndex += 1; render(); }}, 160); }}
document.getElementById("btn-prev").addEventListener("click", () => {{ currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length; render(); }});
document.getElementById("btn-next").addEventListener("click", () => {{ currentIndex = (currentIndex + 1) % ITEMS.length; render(); }});
document.getElementById("btn-left").addEventListener("click", () => castVote("left"));
document.getElementById("btn-tie").addEventListener("click", () => castVote("tie"));
document.getElementById("btn-right").addEventListener("click", () => castVote("right"));
document.getElementById("btn-export").addEventListener("click", () => {{ const b = new Blob([JSON.stringify({{ ballot: "primary", votes, exported_at: new Date().toISOString() }}, null, 2)], {{ type: "application/json" }}); const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "votes_phase5a_vlm_visual.json"; a.click(); URL.revokeObjectURL(a.href); }});
window.addEventListener("keydown", (e) => {{ if (e.ctrlKey || e.metaKey || e.altKey) return; const k = e.key.toLowerCase(); if (k === "1") castVote("left"); else if (k === "2") castVote("right"); else if (k === "t") castVote("tie"); else if (k === "arrowleft") {{ currentIndex = (currentIndex - 1 + ITEMS.length) % ITEMS.length; render(); }} else if (k === "arrowright") {{ currentIndex = (currentIndex + 1) % ITEMS.length; render(); }} }});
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
        drawer.text((ref_x, 10), f"[{pair_number}/{total_sites}] Target Reference: {item['label']} ({item['domain']})", fill=(244, 244, 245), font=font)
        with Image.open(WORK_ROOT / item["ref_image"].lstrip("./")) as opened_ref:
            canvas.paste(opened_ref.convert("RGB").resize((ref_width, ref_height), Image.Resampling.LANCZOS), (ref_x, top_header))
        drawer.rectangle([ref_x, top_header, ref_x + ref_width - 1, top_header + ref_height - 1], outline=(92, 92, 102), width=1)
        label_y = top_header + ref_height + gap
        image_y = label_y + row_header
        drawer.text((padding, label_y + 6), f"[{pair_number}/{total_sites}] Option 1 (Left)", fill=(244, 244, 245), font=font)
        drawer.text((padding + cand_width + gap, label_y + 6), f"[{pair_number}/{total_sites}] Option 2 (Right)", fill=(244, 244, 245), font=font)
        for column_offset, rel_path in ((0, item["left_image"]), (cand_width + gap, item["right_image"])):
            with Image.open(WORK_ROOT / rel_path.lstrip("./")) as opened_cand:
                rgb_cand = opened_cand.convert("RGB")
                crop_height = int(rgb_cand.width * (cand_height / cand_width))
                if rgb_cand.height > crop_height:
                    rgb_cand = rgb_cand.crop((0, 0, rgb_cand.width, crop_height))
                canvas.paste(rgb_cand.resize((cand_width, cand_height), Image.Resampling.LANCZOS), (padding + column_offset, image_y))
            drawer.rectangle([padding + column_offset, image_y, padding + column_offset + cand_width - 1, image_y + cand_height - 1], outline=(63, 63, 70), width=1)
        canvas.save(ARTIFACT_ROOT / f"vlm5a_pair_{pair_number:02d}.png", format="PNG")


def _build_blind_ballot(png_lookup: dict[str, dict[str, Path]]) -> None:
    if BALLOT_PRIMARY_ROOT.exists():
        shutil.rmtree(BALLOT_PRIMARY_ROOT)
    BALLOT_PRIMARY_ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(501)
    ballot_items: list[dict[str, str]] = []
    answer_key: dict[str, dict[str, dict[str, str]]] = {"primary": {}}
    for site_spec in SITES:
        site_id = site_spec["id"]
        short_id = site_spec["short_id"]
        shutil.copy2(M_CANON_PROOFS_ROOT / site_id / "desktop-light.png", BALLOT_PRIMARY_ROOT / f"{short_id}_ref.png")
        pair = [
            ("helium_craft_bon4", png_lookup[site_id]["helium_craft_bon4"]),
            ("vlm_self_visual", png_lookup[site_id]["vlm_self_visual"]),
        ]
        left_entry, right_entry = (pair[0], pair[1]) if rng.random() < 0.5 else (pair[1], pair[0])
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
        title="Blind Visual-Critique Rebuild Review (Phase 5A)",
        subtitle=(
            "Target reference website on top. Below are two independent brand-neutral rebuilds "
            "generated by the same model. Left and Right positions are randomized. Pick which "
            "side shows stronger visual craft, clarity, and alignment with the target."
        ),
        items=ballot_items,
    )
    (WORK_ROOT / "review.html").write_text(ballot_html, encoding="utf-8")
    ANSWER_KEY_PATH.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    _render_three_panel_pngs(ballot_items)


def _score_exported_votes(votes_path: Path) -> None:
    answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))["primary"]
    votes = dict(json.loads(votes_path.read_text(encoding="utf-8")).get("votes", {}))
    wins_vlm = 0
    wins_opp = 0
    ties = 0
    details: list[dict[str, str]] = []
    for site_id, sides in answer_key.items():
        choice = str(votes.get(site_id, "")).lower()
        if choice == "tie":
            winner_arm = "tie"
            ties += 1
        elif choice in ("left", "right"):
            winner_arm = str(sides[choice])
            if winner_arm == "vlm_self_visual":
                wins_vlm += 1
            else:
                wins_opp += 1
        else:
            continue
        details.append({"site_id": site_id, "vote": choice, "winner": winner_arm})
    decisive = wins_vlm + wins_opp
    binomial_p = float(stats.binomtest(wins_vlm, decisive, 0.5).pvalue) if decisive > 0 else 1.0
    print(
        json.dumps(
            {
                "opponent": "helium_craft_bon4",
                "voted_sites": len(details),
                "wins_vlm_self_visual": wins_vlm,
                "wins_helium_craft_bon4": wins_opp,
                "ties": ties,
                "decisive_win_rate_vlm": round((wins_vlm / decisive) if decisive > 0 else 0.0, 4),
                "two_sided_binomial_p": round(binomial_p, 6),
                "details": details,
            },
            indent=2,
        )
    )


def _run_experiment() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required in environment.")
    loupe_command = _resolve_loupe_command()
    phase4c_scorecard = json.loads(PHASE4C_SCORECARD_PATH.read_text(encoding="utf-8"))
    m_canon_by_id = {str(entry["id"]): entry for entry in load_m_canon()}

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load checkpoints.")

    # Prepare reference vectors + jobs for Track 1A (self visual) and Track 1B (ref visual).
    ref_vectors: dict[str, dict[str, np.ndarray]] = {}
    generation_jobs: list[tuple[str, str, str, list[Path], Path, Path]] = []
    source_paths: dict[str, dict[str, tuple[Path, Path]]] = {}

    for site_spec in SITES:
        site_id = site_spec["id"]
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        canon_entry = m_canon_by_id[site_id]
        ref_taste = np.asarray(canon_entry["taste_embedding"], dtype=np.float64)
        ref_taste = ref_taste / max(float(np.linalg.norm(ref_taste)), 1e-8)
        ref_style = np.asarray(canon_entry["style_embedding"], dtype=np.float64)
        ref_style = ref_style / max(float(np.linalg.norm(ref_style)), 1e-8)
        with Image.open(ref_png) as opened_ref:
            ref_palette = extract_palette_moments(opened_ref.convert("RGB"))[:5].astype(np.float64)
        ref_siglip, ref_dino = _extract_raw_backbone_pair(scorer, ref_png)
        ref_vectors[site_id] = {
            "taste": ref_taste,
            "style": ref_style,
            "palette": ref_palette,
            "siglip_raw": ref_siglip,
            "dino_raw": ref_dino,
        }

        a2_tag = str(phase4c_scorecard["per_site"][site_id]["helium_craft_bon4"]["selected_tag"])
        a2_html = PHASE4B_ROOT / "pages" / site_id / f"neutral_{a2_tag}.html"
        a2_png = PHASE4C_ROOT / "winner_proofs" / site_id / "helium_craft_bon4" / "desktop-light.png"

        b4c_tag = str(phase4c_scorecard["per_site"][site_id]["helium_planish_v4c"]["selected_tag"])
        b4c_html = PHASE4C_ROOT / "pages" / site_id / f"planish_{b4c_tag}.html"
        b4c_png = PHASE4C_ROOT / "winner_proofs" / site_id / "helium_planish_v4c" / "desktop-light.png"
        b4c_findings = dict(phase4c_scorecard["per_site"][site_id]["helium_planish_v4c"]["finding_counts"])
        profile = dict(phase4c_scorecard["fused_profiles"][site_id])
        target_words = int(profile["target_word_budget"])
        draft_html = b4c_html.read_text(encoding="utf-8", errors="replace")

        source_paths[site_id] = {
            "helium_craft_bon4": (a2_html, a2_png),
            "helium_planish_v4c": (b4c_html, b4c_png),
        }

        finding_note = (
            ", ".join(f"{kind}={count}" for kind, count in b4c_findings.items())
            if b4c_findings
            else "none (0 findings)"
        )
        token_summary = (
            f"ground={profile['ground_hex']}, surface={profile['surface_hex']}, border={profile['border_hex']}, "
            f"ink={profile['ink_hex']}, accent={profile['accent_hex']}, font={profile['google_font_suggestion']}, "
            f"max_words={target_words}"
        )

        self_prompt = "\n\n".join(
            [
                site_spec["brief"],
                "VISUAL SELF-CRITIQUE & REFINE:\n"
                "Inspect the attached screenshot of your current desktop render as a senior design engineer.\n"
                f"Current deterministic layout findings: {finding_note}.\n"
                f"Target tokens: {token_summary}.\n"
                "Fix every visible cramped area, misalignment, weak spacing rhythm, contrast issue, or awkward SVG proportion. "
                "Elevate typographic clarity and visual poise while keeping zero eyebrows/kickers, zero decorative chips/pills, and terse copy.",
                "EXISTING HTML DRAFT:\n```html\n" + draft_html + "\n```",
                SHARED_HTML_CONSTRAINT,
            ]
        )
        ref_prompt = "\n\n".join(
            [
                site_spec["brief"],
                "VISUAL REFERENCE-DIFF CRITIQUE & REFINE:\n"
                "Image 1 is the target frontier website reference. Image 2 is your current brand-neutral render.\n"
                f"Current deterministic layout findings on Image 2: {finding_note}.\n"
                f"Target tokens: {token_summary}.\n"
                "Compare Image 2 directly against Image 1 for spatial rhythm, vertical visual weight, whitespace ratio, typography scale, contrast restraint, and overall polish. "
                "Close the visual quality gap while keeping brand-neutral copy (do NOT copy reference brand names, logos, or exact text), zero eyebrows/kickers, zero decorative chips/pills, and terse copy.",
                "EXISTING HTML DRAFT:\n```html\n" + draft_html + "\n```",
                SHARED_HTML_CONSTRAINT,
            ]
        )

        generation_jobs.append(
            (
                site_id,
                "vlm_self_visual",
                self_prompt,
                [b4c_png],
                PAGES_ROOT / site_id / "vlm_self_visual.html",
                USAGE_ROOT / site_id / "vlm_self_visual.json",
            )
        )
        generation_jobs.append(
            (
                site_id,
                "vlm_ref_visual",
                ref_prompt,
                [ref_png, b4c_png],
                PAGES_ROOT / site_id / "vlm_ref_visual.html",
                USAGE_ROOT / site_id / "vlm_ref_visual.json",
            )
        )

    print(f"[phase5a] Running {len(generation_jobs)} multimodal VLM critique calls via {GEMINI_MODEL}...", flush=True)
    usage_records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(
                _generate_cached_visual,
                prompt_text=prompt_text,
                image_paths=image_paths,
                html_out_path=html_path,
                usage_out_path=usage_path,
                api_key=api_key,
            ): (site_id, arm_name)
            for site_id, arm_name, prompt_text, image_paths, html_path, usage_path in generation_jobs
        }
        for future in as_completed(future_map):
            site_id, arm_name = future_map[future]
            usage_record = future.result()
            usage_record["site_id"] = site_id
            usage_record["arm"] = arm_name
            usage_records.append(usage_record)
            print(
                f"  vlm {site_id}/{arm_name}: {usage_record['bytes']} B, "
                f"in={usage_record['prompt_tokens']} out={usage_record['completion_tokens']} thoughts={usage_record['thoughts_tokens']}",
                flush=True,
            )

    # Render new pages & evaluate all 4 arms on identical metrics.
    per_site: dict[str, dict[str, dict[str, object]]] = {}
    png_lookup: dict[str, dict[str, Path]] = {}
    blank_count = 0

    for site_spec in SITES:
        site_id = site_spec["id"]
        target_words = int(phase4c_scorecard["fused_profiles"][site_id]["target_word_budget"])
        vectors = ref_vectors[site_id]
        per_site[site_id] = {}
        png_lookup[site_id] = {}

        for base_arm in ("helium_craft_bon4", "helium_planish_v4c"):
            html_path, png_path = source_paths[site_id][base_arm]
            cached_report = phase4c_scorecard["per_site"][site_id][base_arm]
            loupe_craft = {
                "v_det": cached_report["v_det"],
                "n_findings": cached_report["n_findings"],
                "passed": cached_report["passed_loupe"],
                "finding_counts": cached_report["finding_counts"],
            }
            per_site[site_id][base_arm] = _score_render_metrics(scorer, png_path, html_path, loupe_craft, target_words, vectors)
            png_lookup[site_id][base_arm] = png_path

        for new_arm in ("vlm_self_visual", "vlm_ref_visual"):
            html_path = PAGES_ROOT / site_id / f"{new_arm}.html"
            loupe_report = _capture_loupe(html_path, PROOFS_ROOT / site_id / new_arm, loupe_command)
            png_path = Path(str(loupe_report["png_path"]))
            if bool(loupe_report["is_blank"]):
                blank_count += 1
            per_site[site_id][new_arm] = _score_render_metrics(scorer, png_path, html_path, loupe_report["craft"], target_words, vectors)
            png_lookup[site_id][new_arm] = png_path

    arm_summaries: dict[str, dict[str, object]] = {}
    for arm_name in ("helium_craft_bon4", "helium_planish_v4c", "vlm_self_visual", "vlm_ref_visual"):
        rows = [per_site[site_spec["id"]][arm_name] for site_spec in SITES]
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

    def _improved_vs_v4c(arm_name: str) -> int:
        wins = 0
        for site_spec in SITES:
            site_id = site_spec["id"]
            base_row = per_site[site_id]["helium_planish_v4c"]
            new_row = per_site[site_id][arm_name]
            better_craft = (
                int(new_row["n_findings"]) < int(base_row["n_findings"])
                or float(new_row["v_det"]) > float(base_row["v_det"]) + 1e-6
            )
            better_raw = float(new_row["raw_combined_cos_to_ref"]) > float(base_row["raw_combined_cos_to_ref"]) + 0.005
            if (better_craft and float(new_row["ref_align_score"]) >= float(base_row["ref_align_score"]) - 0.05) or (
                better_raw and int(new_row["n_findings"]) <= int(base_row["n_findings"])
            ):
                wins += 1
        return wins

    _build_blind_ballot(png_lookup)

    total_prompt = sum(int(record["prompt_tokens"]) for record in usage_records)
    total_completion = sum(int(record["completion_tokens"]) for record in usage_records)
    total_thoughts = sum(int(record.get("thoughts_tokens", 0)) for record in usage_records)
    scorecard = {
        "benchmark": "phase5a_vlm_visual_critique",
        "generator_model": GEMINI_MODEL,
        "thinking_level": THINKING_LEVEL,
        "blank_renders": blank_count,
        "improved_over_v4c": {
            "text_only_phase4c_baseline": "0/4",
            "vlm_self_visual": f"{_improved_vs_v4c('vlm_self_visual')}/4",
            "vlm_ref_visual": f"{_improved_vs_v4c('vlm_ref_visual')}/4",
        },
        "usage": {
            "total_calls": len(usage_records),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "thoughts_tokens": total_thoughts,
            "total_tokens": total_prompt + total_completion + total_thoughts,
        },
        "arm_summaries": arm_summaries,
        "per_site": per_site,
        "blind_ballot": {
            "primary_relative_path": "data/phase5a_vlm_visual/review.html",
            "comparison": "helium_craft_bon4 vs vlm_self_visual",
            "human_votes_status": "pending",
        },
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n[phase5a] SUMMARY:", flush=True)
    print(
        f"  blank={blank_count} improved_vs_v4c: self={scorecard['improved_over_v4c']['vlm_self_visual']} "
        f"ref={scorecard['improved_over_v4c']['vlm_ref_visual']} "
        f"| tokens={total_prompt + total_completion + total_thoughts}",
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
    parser = argparse.ArgumentParser(description="Phase 5A multimodal VLM visual critique-refine benchmark.")
    parser.add_argument("--score-votes", type=Path, default=None, help="Score exported blind votes JSON.")
    arguments = parser.parse_args()
    if arguments.score_votes is not None:
        _score_exported_votes(arguments.score_votes)
        return
    _run_experiment()


if __name__ == "__main__":
    main()
