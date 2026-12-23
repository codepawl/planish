"""Capture and score a frontier real-web `M_canon` reference bank (`fixtures/calibration/m_canon.json`).

Stores ONLY MIT-safe metadata plus derived 32-dim embeddings and scalar `loupe`/neural scores.
Rendered screenshots remain under gitignored `data/m_canon/proofs/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.inference import PlanishUIScorer
from planish.ui_features import compute_loupe_vdet

PROOFS_DIR = REPO_ROOT / "data" / "m_canon" / "proofs"
OUT_PATH = REPO_ROOT / "fixtures" / "calibration" / "m_canon.json"

FRONTIER_SITES: list[dict[str, str]] = [
    {"id": "linear", "label": "Linear", "url": "https://linear.app", "designer": "Karri Saarinen / Linear Design"},
    {"id": "stripe", "label": "Stripe", "url": "https://stripe.com", "designer": "Stripe Design"},
    {"id": "vercel", "label": "Vercel", "url": "https://vercel.com", "designer": "Vercel / Geist Design"},
    {"id": "raycast", "label": "Raycast", "url": "https://raycast.com", "designer": "Raycast Design"},
    {"id": "teenage_engineering", "label": "Teenage Engineering", "url": "https://teenage.engineering", "designer": "Jesper Kouthoofd"},
    {"id": "rauno", "label": "Rauno Freiberg", "url": "https://rauno.me", "designer": "Rauno Freiberg"},
    {"id": "emilkowalski", "label": "Emil Kowalski", "url": "https://emilkowal.ski", "designer": "Emil Kowalski"},
    {"id": "cursor", "label": "Cursor", "url": "https://cursor.com", "designer": "Cursor Design"},
    {"id": "resend", "label": "Resend", "url": "https://resend.com", "designer": "Resend Design"},
    {"id": "anthropic", "label": "Anthropic", "url": "https://anthropic.com", "designer": "Anthropic Design"},
    {"id": "fly", "label": "Fly.io", "url": "https://fly.io", "designer": "Fly.io Design"},
    {"id": "basecamp", "label": "Basecamp", "url": "https://basecamp.com", "designer": "37signals Design"},
    {"id": "gumroad", "label": "Gumroad", "url": "https://gumroad.com", "designer": "Gumroad Design"},
    {"id": "poolsuite", "label": "Poolsuite", "url": "https://poolsuite.net", "designer": "Poolsuite Studio"},
    {"id": "astro", "label": "Astro", "url": "https://astro.build", "designer": "Astro Design"},
]


def _resolve_loupe() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "loupe")
    if candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
        return ["node", candidate]
    on_path = shutil.which(candidate)
    if on_path:
        return [on_path]
    raise FileNotFoundError("loupe binary not found; set LOUPE_BIN.")


def _capture_site(site: dict[str, str], loupe_cmd: list[str]) -> tuple[dict[str, object] | None, Path | None, str | None]:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    site_dir = PROOFS_DIR / site["id"]
    png_path = site_dir / "desktop-light.png"
    json_cache = site_dir / "loupe_report.json"
    if png_path.is_file() and json_cache.is_file():
        try:
            return json.loads(json_cache.read_text(encoding="utf-8")), png_path, None
        except json.JSONDecodeError:
            pass

    site_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *loupe_cmd,
        "--url",
        site["url"],
        "--no-crawl",
        "--viewports",
        "desktop",
        "--proof",
        str(site_dir),
        "--themes",
        "light",
        "--dpr",
        "1",
        "--wait",
        "1800",
        "--format",
        "json",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=65,
        )
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    raw = completed.stdout.strip()
    if not raw:
        return None, None, f"empty_stdout:{completed.stderr.strip()[:100]}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, None, f"json_error:{error}"
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not png_path.is_file():
        return None, None, "missing_png"
    return payload, png_path, None


def main() -> None:
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)
    loupe_cmd = _resolve_loupe()
    scorer = PlanishUIScorer()
    if not scorer.load():
        raise RuntimeError(scorer.unavailable_reason or "Failed to load PlanishUIScorer.")

    sites_out: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for site in FRONTIER_SITES:
        payload, png_path, error = _capture_site(site, loupe_cmd)
        if error is not None or payload is None or png_path is None:
            print(f"  SKIP {site['id']:20s}: {error}")
            skipped.append({"id": site["id"], "url": site["url"], "reason": str(error)})
            continue
        with Image.open(png_path) as raw_image:
            rgb_std = float(np.std(np.asarray(raw_image.convert("RGB"), dtype=np.float32)))
        if rgb_std < 3.0:
            print(f"  SKIP {site['id']:20s}: blank_render (std={rgb_std:.2f})")
            skipped.append({"id": site["id"], "url": site["url"], "reason": f"blank_render:{rgb_std:.2f}"})
            continue

        craft = compute_loupe_vdet(payload)
        neural = scorer.score_image(png_path, html_path=None)
        record = {
            "id": site["id"],
            "label": site["label"],
            "url": site["url"],
            "designer": site["designer"],
            "v_det": round(float(craft["v_det"]), 4),
            "n_findings": int(craft["n_findings"]),
            "passed": bool(craft["passed"]),
            "craft_pred": round(float(neural["craft_pred"]), 4),
            "craft_uncertainty": round(float(neural["craft_uncertainty"]), 4),
            "slop_prob": round(float(neural["slop_prob"]), 4),
            "taste_embedding": [round(float(value), 6) for value in neural["taste_embedding"]],
            "style_embedding": [round(float(value), 6) for value in neural["style_embedding"]],
        }
        sites_out.append(record)
        print(
            f"  OK   {site['id']:20s} | v_det={record['v_det']:.3f} (f={record['n_findings']}) "
            f"| craft={record['craft_pred']:.3f} | slop={record['slop_prob']:.3f} | std={rgb_std:.1f}"
        )

    output = {
        "version": "0.2.0",
        "repo_id": "codepawl/planish",
        "dim": 32,
        "captured_count": len(sites_out),
        "skipped_count": len(skipped),
        "sites": sites_out,
        "skipped": skipped,
    }
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {len(sites_out)}/{len(FRONTIER_SITES)} frontier sites to {OUT_PATH}")


if __name__ == "__main__":
    main()
