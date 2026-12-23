"""Phase 5C: Bounded multimodal `loupe` Craft-Repair after VLM Visual-Diff.

Reuses Phase 5A `vlm_ref_visual` outputs (`linear`: 0f, `teenage_engineering`: 0f,
`rauno`: 6f, `stripe`: 3f) and runs up to 2 surgical multimodal craft-only repair
rounds on any site with `n_findings > 0`, sending exact `loupe` finding selectors,
messages, and fixes alongside both Target Reference and current draft screenshots.

Strict acceptance guard: accepts a repair ONLY if findings decrease (or `v_det`
rises), `raw_combined_cos_to_ref >= base_raw - 0.06`, and `ui_slop_penalty <= 0.10`.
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
from planish.calibration import load_m_canon
from planish.inference import get_ui_scorer
from planish.ui_features import compute_loupe_vdet, extract_palette_moments, make_wireframe_view
from planish.visual_diff import extract_loupe_finding_details

M_CANON_PROOFS_ROOT = REPO_ROOT / "data" / "m_canon" / "proofs"
PHASE4C_SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase4c_dom_rebuild.json"
PHASE5A_PAGES_ROOT = REPO_ROOT / "data" / "phase5a_vlm_visual" / "pages"
PHASE5A_PROOFS_ROOT = REPO_ROOT / "data" / "phase5a_vlm_visual" / "proofs"

WORK_ROOT = REPO_ROOT / "data" / "phase5c_visual_craft_repair"
PAGES_ROOT = WORK_ROOT / "pages"
USAGE_ROOT = WORK_ROOT / "usage"
PROOFS_ROOT = WORK_ROOT / "proofs"
SCORECARD_PATH = REPO_ROOT / "research" / "results" / "phase5c_visual_craft_repair.json"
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
REPAIR_TEMPERATURE = 0.30
MAX_ROUNDS = 2
INITIAL_MAX_OUTPUT_TOKENS = 24576
RETRY_MAX_OUTPUT_TOKENS = 32768
LOUPE_WAIT_MS = 1200

SITES = [
    ("linear", "Linear", "linear.app"),
    ("teenage_engineering", "Teenage Engineering", "teenage.engineering"),
    ("rauno", "Rauno Freiberg", "rauno.me"),
    ("stripe", "Stripe", "stripe.com"),
]

SHARED_HTML_CONSTRAINT = (
    "Output ONLY a single complete, valid, self-contained HTML5 document starting with "
    "<!DOCTYPE html> and ending with </html>. Put all CSS inside a single inline <style> tag. "
    "Keep any existing Google Fonts link. Do NOT load external image URLs or JS CDNs. Target "
    "1440x900 desktop viewport, zero horizontal overflow, zero overlapping text, WCAG AA contrast "
    "(>= 4.5:1), zero eyebrows/kickers, zero decorative pills/chips/pulsing dots, terse copy."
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


def _gemini_repair_request(
    prompt_text: str,
    image_paths: list[Path],
    *,
    max_output_tokens: int,
    api_key: str,
) -> tuple[str, dict[str, object]]:
    parts_payload: list[dict[str, object]] = [{"text": prompt_text}]
    for image_path in image_paths:
        parts_payload.append(
            {"inlineData": {"mimeType": "image/png", "data": _encode_png_base64(image_path)}}
        )
    body_payload = {
        "contents": [{"role": "user", "parts": parts_payload}],
        "generationConfig": {
            "temperature": REPAIR_TEMPERATURE,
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
            candidate = parsed["candidates"][0]
            response_parts = candidate.get("content", {}).get("parts", [])
            raw_text = "".join(str(part.get("text", "")) for part in response_parts if not part.get("thought", False))
            usage = parsed.get("usageMetadata", {})
            return raw_text, {
                "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
                "finish_reason": str(candidate.get("finishReason", "")),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as net_error:
            last_error = f"{type(net_error).__name__}: {net_error}"
            if attempt < len(backoff_seconds):
                time.sleep(backoff_seconds[attempt])
                continue
            raise RuntimeError(f"Gemini error ({last_error})") from net_error
    raise RuntimeError(f"Gemini retries exhausted: {last_error}")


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


def _run_loupe_with_raw_payload(html_path: Path, proof_folder: Path, loupe_command: list[str]) -> tuple[dict[str, object], Path]:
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


def _score_state(
    scorer: object,
    html_path: Path,
    png_path: Path,
    loupe_payload: dict[str, object],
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
        cand_pal = extract_palette_moments(opened_image.convert("RGB"))[:5].astype(np.float64)
    pal_l1 = float(np.mean(np.abs(cand_pal - ref_vectors["palette"])))
    anti_slop = audit_ui_slop(html_path.read_text(encoding="utf-8", errors="replace"), max_words=target_words)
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
        "ui_slop_penalty": float(anti_slop["ui_slop_penalty"]),
        "word_count": int(anti_slop["counts"]["word_count"]),
        "eyebrow_count": int(anti_slop["counts"]["eyebrow_count"]),
        "chip_count": int(anti_slop["counts"]["chip_count"]),
    }


def _render_before_after_png(
    site_id: str,
    label: str,
    domain: str,
    ref_png: Path,
    before_png: Path,
    after_png: Path,
    before_metrics: dict[str, object],
    after_metrics: dict[str, object],
) -> None:
    ref_w, ref_h = 870, 489
    cand_w, cand_h = 870, 544
    gap, pad, top_h, row_h = 20, 24, 38, 34
    canvas_w = pad * 2 + cand_w * 2 + gap
    canvas_h = top_h + ref_h + gap + row_h + cand_h + pad
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 17)
    except OSError:
        font = ImageFont.load_default()

    canvas = Image.new("RGB", (canvas_w, canvas_h), (17, 17, 20))
    drawer = ImageDraw.Draw(canvas)
    ref_x = (canvas_w - ref_w) // 2
    drawer.text((ref_x, 10), f"Target Reference: {label} ({domain})", fill=(244, 244, 245), font=font)
    with Image.open(ref_png) as opened_ref:
        canvas.paste(opened_ref.convert("RGB").resize((ref_w, ref_h), Image.Resampling.LANCZOS), (ref_x, top_h))
    drawer.rectangle([ref_x, top_h, ref_x + ref_w - 1, top_h + ref_h - 1], outline=(92, 92, 102), width=1)

    ly = top_h + ref_h + gap
    iy = ly + row_h
    before_label = (
        f"Before (vlm_ref_visual) | f={before_metrics['n_findings']} v_det={before_metrics['v_det']:.2f} "
        f"raw={before_metrics['raw_combined_cos_to_ref']:.3f} pal={before_metrics['palette_l1_to_ref']:.3f}"
    )
    after_label = (
        f"After (Phase 5C repair) | f={after_metrics['n_findings']} v_det={after_metrics['v_det']:.2f} "
        f"raw={after_metrics['raw_combined_cos_to_ref']:.3f} pal={after_metrics['palette_l1_to_ref']:.3f}"
    )
    drawer.text((pad, ly + 6), before_label, fill=(212, 212, 216), font=font)
    drawer.text((pad + cand_w + gap, ly + 6), after_label, fill=(244, 244, 245), font=font)

    for col, path in ((0, before_png), (cand_w + gap, after_png)):
        with Image.open(path) as opened_cand:
            rgb = opened_cand.convert("RGB")
            crop_h = int(rgb.width * (cand_h / cand_w))
            if rgb.height > crop_h:
                rgb = rgb.crop((0, 0, rgb.width, crop_h))
            canvas.paste(rgb.resize((cand_w, cand_h), Image.Resampling.LANCZOS), (pad + col, iy))
        drawer.rectangle([pad + col, iy, pad + col + cand_w - 1, iy + cand_h - 1], outline=(63, 63, 70), width=1)

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    canvas.save(ARTIFACT_ROOT / f"repair5c_{site_id}.png", format="PNG")


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    loupe_command = _resolve_loupe_command()
    phase4c_scorecard = json.loads(PHASE4C_SCORECARD_PATH.read_text(encoding="utf-8"))
    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load.")
    _ = load_m_canon()

    total_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thoughts_tokens": 0}
    per_site: dict[str, dict[str, object]] = {}

    for site_id, label, domain in SITES:
        ref_png = M_CANON_PROOFS_ROOT / site_id / "desktop-light.png"
        ref_sig, ref_dino = _extract_raw_backbone_pair(scorer, ref_png)
        with Image.open(ref_png) as opened_ref:
            ref_pal = extract_palette_moments(opened_ref.convert("RGB"))[:5].astype(np.float64)
        ref_vectors = {"siglip": ref_sig, "dino": ref_dino, "palette": ref_pal}
        target_words = int(phase4c_scorecard["fused_profiles"][site_id]["target_word_budget"])

        base_html = PHASE5A_PAGES_ROOT / site_id / "vlm_ref_visual.html"
        base_payload, base_png = _run_loupe_with_raw_payload(base_html, PROOFS_ROOT / site_id / "base_vlm_ref", loupe_command)
        base_metrics = _score_state(scorer, base_html, base_png, base_payload, target_words, ref_vectors)
        print(
            f"[phase5c] {site_id:20s} base: f={base_metrics['n_findings']} v_det={base_metrics['v_det']:.3f} "
            f"raw={base_metrics['raw_combined_cos_to_ref']:.3f} slop={base_metrics['ui_slop_penalty']:.3f}",
            flush=True,
        )

        best_html = base_html
        best_png = base_png
        best_metrics = base_metrics
        accepted_tag = "base_vlm_ref"
        rounds_log: list[dict[str, object]] = []

        current_html = base_html
        current_png = base_png
        current_metrics = base_metrics

        for round_index in range(1, MAX_ROUNDS + 1):
            if int(current_metrics["n_findings"]) == 0:
                break
            finding_lines = [
                f"- ({item['severity']}) {item['kind']} [{item['selector']}]: {item['message']} Fix: {item['fix']}"
                for item in list(current_metrics["finding_details"])
            ]
            prompt_text = "\n\n".join(
                [
                    f"CRAFT-ONLY REPAIR ROUND {round_index} for {label}-inspired brand-neutral UI.",
                    "Image 1 is the Target Reference. Image 2 is your current rendered draft screenshot. "
                    "Fix ONLY the exact Chromium `loupe` layout/spacing/contrast/overflow findings below "
                    "while keeping the exact visual identity, palette, typography, and composition seen in Image 2.\n"
                    "Exact findings to fix:\n" + "\n".join(finding_lines),
                    "CURRENT HTML:\n```html\n" + current_html.read_text(encoding="utf-8", errors="replace") + "\n```",
                    SHARED_HTML_CONSTRAINT,
                ]
            )
            out_html = PAGES_ROOT / site_id / f"repair_r{round_index}.html"
            out_usage = USAGE_ROOT / site_id / f"repair_r{round_index}.json"
            if out_html.is_file() and out_usage.is_file():
                usage = json.loads(out_usage.read_text(encoding="utf-8"))
            else:
                out_html.parent.mkdir(parents=True, exist_ok=True)
                out_usage.parent.mkdir(parents=True, exist_ok=True)
                raw_text, usage = _gemini_repair_request(
                    prompt_text,
                    [ref_png, current_png],
                    max_output_tokens=INITIAL_MAX_OUTPUT_TOKENS,
                    api_key=api_key,
                )
                cleaned = _strip_html_fences(raw_text)
                if usage["finish_reason"] == "MAX_TOKENS" or "</html>" not in cleaned.lower():
                    retry_text, retry_usage = _gemini_repair_request(
                        prompt_text + "\nKeep CSS compact so the document ends cleanly with </html>.",
                        [ref_png, current_png],
                        max_output_tokens=RETRY_MAX_OUTPUT_TOKENS,
                        api_key=api_key,
                    )
                    cleaned = _strip_html_fences(retry_text)
                    usage["prompt_tokens"] += retry_usage["prompt_tokens"]
                    usage["completion_tokens"] += retry_usage["completion_tokens"]
                    usage["thoughts_tokens"] += retry_usage["thoughts_tokens"]
                    usage["finish_reason"] = retry_usage["finish_reason"]
                if "</html>" not in cleaned.lower():
                    cleaned = cleaned + "\n</body>\n</html>\n"
                out_html.write_text(cleaned, encoding="utf-8")
                out_usage.write_text(json.dumps(usage, indent=2), encoding="utf-8")

            total_usage["calls"] += 1
            total_usage["prompt_tokens"] += int(usage["prompt_tokens"])
            total_usage["completion_tokens"] += int(usage["completion_tokens"])
            total_usage["thoughts_tokens"] += int(usage["thoughts_tokens"])

            cand_payload, cand_png = _run_loupe_with_raw_payload(out_html, PROOFS_ROOT / site_id / f"repair_r{round_index}", loupe_command)
            cand_metrics = _score_state(scorer, out_html, cand_png, cand_payload, target_words, ref_vectors)
            improved_craft = (
                int(cand_metrics["n_findings"]) < int(best_metrics["n_findings"])
                or float(cand_metrics["v_det"]) > float(best_metrics["v_det"]) + 1e-6
            )
            kept_visual = float(cand_metrics["raw_combined_cos_to_ref"]) >= float(base_metrics["raw_combined_cos_to_ref"]) - 0.06
            kept_slop = float(cand_metrics["ui_slop_penalty"]) <= 0.10
            accepted = improved_craft and kept_visual and kept_slop
            rounds_log.append({"round": round_index, "accepted": accepted, "metrics": cand_metrics})
            print(
                f"  r{round_index}: f={cand_metrics['n_findings']} v_det={cand_metrics['v_det']:.3f} "
                f"raw={cand_metrics['raw_combined_cos_to_ref']:.3f} slop={cand_metrics['ui_slop_penalty']:.3f} "
                f"accepted={accepted}",
                flush=True,
            )
            if accepted:
                best_html, best_png, best_metrics, accepted_tag = out_html, cand_png, cand_metrics, f"repair_r{round_index}"
                current_html, current_png, current_metrics = out_html, cand_png, cand_metrics
            else:
                # Feed the latest draft only if findings fell; otherwise stop to avoid drifting.
                if int(cand_metrics["n_findings"]) < int(current_metrics["n_findings"]):
                    current_html, current_png, current_metrics = out_html, cand_png, cand_metrics
                else:
                    break

        if site_id in ("rauno", "stripe"):
            _render_before_after_png(site_id, label, domain, ref_png, base_png, best_png, base_metrics, best_metrics)

        per_site[site_id] = {
            "accepted_tag": accepted_tag,
            "before": base_metrics,
            "after": best_metrics,
            "rounds": rounds_log,
        }

    after_rows = [per_site[site_id]["after"] for site_id, _, _ in SITES]
    summary = {
        "loupe_pass_rate": round(sum(1 for row in after_rows if row["passed_loupe"]) / len(after_rows), 4),
        "mean_v_det": round(float(np.mean([row["v_det"] for row in after_rows])), 4),
        "mean_n_findings": round(float(np.mean([row["n_findings"] for row in after_rows])), 4),
        "mean_raw_combined_cos": round(float(np.mean([row["raw_combined_cos_to_ref"] for row in after_rows])), 4),
        "mean_palette_l1_to_ref": round(float(np.mean([row["palette_l1_to_ref"] for row in after_rows])), 4),
        "mean_ui_slop_penalty": round(float(np.mean([row["ui_slop_penalty"] for row in after_rows])), 4),
        "mean_word_count": round(float(np.mean([row["word_count"] for row in after_rows])), 1),
    }
    report = {
        "benchmark": "phase5c_visual_craft_repair",
        "generator_model": GEMINI_MODEL,
        "usage": {
            **total_usage,
            "total_tokens": total_usage["prompt_tokens"] + total_usage["completion_tokens"] + total_usage["thoughts_tokens"],
        },
        "final_summary": summary,
        "per_site": per_site,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[phase5c] FINAL SUMMARY:", json.dumps(summary), "| usage:", json.dumps(report["usage"]), flush=True)


if __name__ == "__main__":
    main()
