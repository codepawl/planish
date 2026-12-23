"""Build bundled `fixtures/calibration/exemplar_embeddings.json` for zero-cache installs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.calibration import load_catalog
from planish.inference import PlanishUIScorer

OUT_PATH = REPO_ROOT / "fixtures" / "calibration" / "exemplar_embeddings.json"
PROOFS_DIR = REPO_ROOT / "data" / "aescode_slice" / "proofs"


def _resolve_loupe() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "loupe")
    if candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
        return ["node", candidate]
    on_path = shutil.which(candidate)
    if on_path:
        return [on_path]
    raise FileNotFoundError("loupe binary not found; set LOUPE_BIN.")


def _ensure_png(html_path: Path, stem: str, temp_root: Path) -> Path:
    cached = PROOFS_DIR / f"cal_{stem}" / "desktop-light.png"
    if cached.is_file():
        return cached
    out_dir = temp_root / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *_resolve_loupe(),
        "--file",
        str(html_path),
        "--no-crawl",
        "--viewports",
        "desktop",
        "--proof",
        str(out_dir),
        "--themes",
        "light",
        "--dpr",
        "1",
        "--wait",
        "600",
        "--format",
        "json",
    ]
    subprocess.run(command, capture_output=True, text=True, check=True, timeout=45)
    png_path = out_dir / "desktop-light.png"
    if not png_path.is_file():
        raise FileNotFoundError(f"loupe did not emit PNG for {html_path}")
    return png_path


def main() -> None:
    templates = load_catalog()
    scorer = PlanishUIScorer()
    if not scorer.load():
        raise RuntimeError(scorer.unavailable_reason or "Failed to load PlanishUIScorer.")

    exemplars: dict[str, dict[str, object]] = {}
    with tempfile.TemporaryDirectory(prefix="planish_exemplars_") as temp_dir_str:
        temp_root = Path(temp_dir_str)
        for template in templates:
            template_id = str(template["id"])
            html_path = (REPO_ROOT / "fixtures" / "calibration" / str(template["file"])).resolve()
            png_path = _ensure_png(html_path, html_path.stem, temp_root)
            result = scorer.score_image(png_path, html_path=html_path)
            taste_vec = np.array(result["taste_embedding"], dtype=np.float64)
            style_vec = np.array(result["style_embedding"], dtype=np.float64)
            exemplars[template_id] = {
                "taste_embedding": [round(float(value), 6) for value in taste_vec.tolist()],
                "style_embedding": [round(float(value), 6) for value in style_vec.tolist()],
                "craft_pred": round(float(result["craft_pred"]), 4),
                "slop_prob": round(float(result["slop_prob"]), 4),
            }
            print(
                f"  {template_id:26s} | norm_taste={np.linalg.norm(taste_vec):.4f} "
                f"| craft={result['craft_pred']:.3f} | slop={result['slop_prob']:.3f}"
            )

    payload = {
        "version": "0.2.0",
        "repo_id": "codepawl/planish",
        "human_taste_loaded": True,
        "dim": 32,
        "exemplars": exemplars,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(exemplars)} exemplar embeddings to {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
