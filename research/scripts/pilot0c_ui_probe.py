"""Pilot 0C: UI deterministic craft (loupe) + dual-view slop vs MAYA probe.

Tests four hypotheses on the 20-page controlled UI fixture set:
1. `loupe` V_det separation of Craft-Broken vs High-Craft Distinct (AUROC & pass-rate).
2. AI-Slop detection (kNN density rho_t): Dual-View max(rho_struct, rho_surf)
   vs Whole-Image RGB (SigLIP) only.
3. U_MAYA (multiplicative vs additive) ranking across High-Craft Distinct, AI-Slop,
   and Bizarre Outliers (checking whether garbage outliers fool d_novel).
4. Aggregator comparison: monotonic_lexicographic_score vs hard_filter_score
   vs pre-fix unclipped_buggy_gate_score.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planish.scoring import (
    hard_filter_score,
    maya_utility_additive,
    maya_utility_multiplicative,
    monotonic_lexicographic_score,
    unclipped_buggy_gate_score,
)
from planish.ui_features import (
    compute_loupe_vdet,
    extract_html_structural_stats,
    extract_palette_moments,
    make_wireframe_view,
    quantile_knn_density,
)

import os
LOUPE_BIN = Path(os.environ.get("LOUPE_BIN", "loupe"))
UI_DIR = REPO_ROOT / "planish" / "data" / "ui_pilot"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot0c_ui_probe.json"
DINO_MODEL = "facebook/dinov2-small"
SIGLIP_MODEL = "google/siglip-base-patch16-224"


def _run_loupe(html_path: Path, proof_dir: Path) -> tuple[dict[str, object], Path]:
    """Run real `loupe` CLI on one HTML fixture and return parsed JSON + desktop PNG."""
    desktop_png = proof_dir / "desktop-light.png"
    json_cache = proof_dir / "loupe_report.json"
    if desktop_png.exists() and json_cache.exists():
        payload = json.loads(json_cache.read_text(encoding="utf-8"))
        return payload, desktop_png

    proof_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "node",
        str(LOUPE_BIN),
        "--file",
        str(html_path),
        "--no-crawl",
        "--viewports",
        "desktop",
        "--proof",
        str(proof_dir),
        "--themes",
        "light",
        "--dpr",
        "1",
        "--format",
        "json",
    ]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    raw = completed.stdout.strip()
    if not raw:
        raise RuntimeError(f"loupe returned empty stdout for {html_path.name}: {completed.stderr[:400]}")
    payload = json.loads(raw)
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not desktop_png.exists():
        raise FileNotFoundError(f"Missing expected screenshot {desktop_png}")
    return payload, desktop_png


def _collect_nested_loupe_findings(payload: dict[str, object]) -> dict[str, object]:
    """Adapt loupe v0.1 nested viewport.base.findings/warnings schema cleanly."""
    normalized_findings: list[dict[str, object]] = []
    for viewport in payload.get("viewports", []) or []:
        if not isinstance(viewport, dict):
            continue
        base = viewport.get("base", {})
        if isinstance(base, dict):
            for bucket in ("findings", "warnings"):
                for item in base.get(bucket, []) or []:
                    if isinstance(item, dict):
                        entry = dict(item)
                        if bucket == "warnings" and "severity" not in entry:
                            entry["severity"] = "warning"
                        normalized_findings.append(entry)
    adapted = {"findings": normalized_findings}
    return compute_loupe_vdet(adapted)


@torch.no_grad()
def _encode_dinov2(images: list[Image.Image]) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding {len(images)} wireframe images with {DINO_MODEL} on {device}...")
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    model.eval()
    inputs = processor(images=images, return_tensors="pt").to(device)
    outputs = model(**inputs)
    # Use CLS token L2-normalized.
    cls_emb = torch.nn.functional.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
    result = cls_emb.cpu().numpy().astype(np.float32)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


@torch.no_grad()
def _encode_siglip(images: list[Image.Image]) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding {len(images)} RGB images with {SIGLIP_MODEL} on {device}...")
    processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL)
    model = AutoModel.from_pretrained(SIGLIP_MODEL).to(device)
    model.eval()
    inputs = processor(images=images, return_tensors="pt").to(device)
    if hasattr(model, "get_image_features"):
        vision_out = model.get_image_features(**inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
    else:
        vision_out = model.vision_model(**inputs).pooler_output
    normed = torch.nn.functional.normalize(vision_out, p=2, dim=1)
    result = normed.cpu().numpy().astype(np.float32)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, secondary_weight: float = 0.5) -> np.ndarray:
    p_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    s_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([p_norm, secondary_weight * s_norm])


def _canonical_novelty(embeddings: np.ndarray, canon_mask: np.ndarray, k_neighbors: int = 2) -> np.ndarray:
    """Compute d_novel = 1 - mean top-k cosine similarity to canonical high-craft pool."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    unit = embeddings / norms
    canon_unit = unit[canon_mask]
    sim_to_canon = unit @ canon_unit.T
    # Exclude self-similarity for items inside canon_mask.
    canon_indices = np.where(canon_mask)[0]
    for col_idx, row_idx in enumerate(canon_indices):
        sim_to_canon[row_idx, col_idx] = -1.0
    k_use = min(k_neighbors, max(1, canon_unit.shape[0] - 1))
    top_k = np.sort(sim_to_canon, axis=1)[:, -k_use:]
    typicality = np.clip(np.mean(top_k, axis=1), 0.0, 1.0)
    return (1.0 - typicality).astype(np.float64)


def main() -> None:
    manifest = json.loads((UI_DIR / "manifest.json").read_text(encoding="utf-8"))
    proof_root = UI_DIR / "proofs"

    rgb_images: list[Image.Image] = []
    wireframe_images: list[Image.Image] = []
    palette_moments: list[np.ndarray] = []
    html_stats: list[np.ndarray] = []
    loupe_results: list[dict[str, object]] = []

    for entry in manifest:
        html_path = UI_DIR / entry["file"]
        proof_dir = proof_root / entry["id"]
        payload, png_path = _run_loupe(html_path, proof_dir)
        craft = _collect_nested_loupe_findings(payload)
        loupe_results.append(craft)

        with Image.open(png_path) as raw_img:
            rgb = raw_img.convert("RGB").copy()
        rgb_images.append(rgb)
        wireframe_images.append(make_wireframe_view(rgb))
        palette_moments.append(extract_palette_moments(rgb))
        html_stats.append(extract_html_structural_stats(html_path))

        print(
            f"  {entry['id']:22s} [{entry['group']:15s}] "
            f"v_det={craft['v_det']:.3f} findings={craft['n_findings']} "
            f"hard_fail={craft['hard_fail']} cats={craft['category_counts']}"
        )

    dino_wire = _encode_dinov2(wireframe_images)
    siglip_rgb = _encode_siglip(rgb_images)
    dom_arr = np.vstack(html_stats)
    pal_arr = np.vstack(palette_moments)

    # Dual-view representations
    phi_struct_wire_only = dino_wire
    phi_struct_full = _unit_concat(dino_wire, dom_arr, secondary_weight=0.75)
    phi_surf_rgb_only = siglip_rgb
    phi_surf_full = _unit_concat(siglip_rgb, pal_arr, secondary_weight=0.35)

    groups = np.array([entry["group"] for entry in manifest])
    v_det = np.array([item["v_det"] for item in loupe_results], dtype=np.float64)
    passed = np.array([bool(item["passed"]) for item in loupe_results])

    # 1. loupe V_det separation: High-Craft Distinct vs Craft-Broken (and vs Outliers).
    hc_mask = groups == "high_craft"
    cb_mask = groups == "craft_broken"
    slop_mask = groups == "ai_slop"
    out_mask = groups == "bizarre_outlier"

    pair_hc_cb = hc_mask | cb_mask
    y_hc_cb = hc_mask[pair_hc_cb].astype(int)
    auroc_vdet_hc_cb = float(roc_auc_score(y_hc_cb, v_det[pair_hc_cb]))

    pair_clean_bad = hc_mask | cb_mask | out_mask
    y_clean_bad = hc_mask[pair_clean_bad].astype(int)
    auroc_vdet_clean_bad = float(roc_auc_score(y_clean_bad, v_det[pair_clean_bad]))

    # 2. AI-Slop detection: Dual-View max(rho_struct, rho_surf) vs RGB-only (SigLIP).
    rho_rgb = quantile_knn_density(phi_surf_rgb_only, k_neighbors=3)
    rho_wire = quantile_knn_density(phi_struct_wire_only, k_neighbors=3)
    rho_struct_full = quantile_knn_density(phi_struct_full, k_neighbors=3)
    rho_surf_full = quantile_knn_density(phi_surf_full, k_neighbors=3)
    rho_dual_vis_only = np.maximum(rho_wire, rho_rgb)
    rho_dual_full = np.maximum(rho_struct_full, rho_surf_full)

    slop_vs_hc = slop_mask | hc_mask
    y_slop = slop_mask[slop_vs_hc].astype(int)
    auroc_slop_rgb = float(roc_auc_score(y_slop, rho_rgb[slop_vs_hc]))
    auroc_slop_wire = float(roc_auc_score(y_slop, rho_wire[slop_vs_hc]))
    auroc_slop_dual_vis = float(roc_auc_score(y_slop, rho_dual_vis_only[slop_vs_hc]))
    auroc_slop_dual_full = float(roc_auc_score(y_slop, rho_dual_full[slop_vs_hc]))

    # 3. MAYA novelty stress test: does d_novel rank Bizarre Outliers as "more novel"?
    d_novel_rgb = _canonical_novelty(phi_surf_rgb_only, hc_mask, k_neighbors=2)
    d_novel_struct = _canonical_novelty(phi_struct_full, hc_mask, k_neighbors=2)
    d_novel_combined = 0.5 * (d_novel_rgb + d_novel_struct)

    kappa_u = 0.40
    maya_mult = maya_utility_multiplicative(d_novel_combined, kappa_u, rho_dual_full, 0.0, 0.0)
    maya_add = maya_utility_additive(d_novel_combined, kappa_u, rho_dual_full, 0.0, 0.0)

    # 4. Aggregator comparison (holding neutral taste u_taste=0.5 to isolate craft+MAYA gating).
    u_taste_neutral = np.full(len(manifest), 0.5, dtype=np.float64)
    score_mono = monotonic_lexicographic_score(v_det, u_taste_neutral, maya_mult, tau_c=0.75)
    score_hard = hard_filter_score(v_det, u_taste_neutral, maya_mult, tau_c=0.75)
    # Demonstrate sign-inversion stress on pre-fix buggy gate with negative MAYA proxy.
    raw_maya_neg = maya_mult - 2.0
    raw_taste_neg = np.full(len(manifest), -0.8, dtype=np.float64)
    score_buggy = unclipped_buggy_gate_score(v_det, raw_taste_neg, raw_maya_neg, tau_c=0.75)

    def _inversions(scores: np.ndarray, pos_mask: np.ndarray, neg_mask: np.ndarray) -> int:
        inv = 0
        for neg_val in scores[neg_mask]:
            for pos_val in scores[pos_mask]:
                if neg_val > pos_val:
                    inv += 1
        return inv

    def _group_means(values: np.ndarray) -> dict[str, float]:
        return {
            grp: float(np.mean(values[groups == grp]))
            for grp in ("high_craft", "ai_slop", "craft_broken", "bizarre_outlier")
        }

    results = {
        "n_pages": int(len(manifest)),
        "models": {"struct": DINO_MODEL, "surf": SIGLIP_MODEL},
        "group_counts": {grp: int(np.sum(groups == grp)) for grp in np.unique(groups)},
        "loupe_vdet": {
            "mean_by_group": _group_means(v_det),
            "pass_rate_by_group": {
                grp: float(np.mean(passed[groups == grp]))
                for grp in ("high_craft", "ai_slop", "craft_broken", "bizarre_outlier")
            },
            "auroc_high_craft_vs_broken": auroc_vdet_hc_cb,
            "auroc_high_craft_vs_broken_and_outlier": auroc_vdet_clean_bad,
        },
        "slop_detection_ai_slop_vs_high_craft": {
            "auroc_rgb_siglip_only": auroc_slop_rgb,
            "auroc_wireframe_dinov2_only": auroc_slop_wire,
            "auroc_dual_visual_only": auroc_slop_dual_vis,
            "auroc_dual_full_with_dom_palette": auroc_slop_dual_full,
            "mean_rho_rgb": _group_means(rho_rgb),
            "mean_rho_wire": _group_means(rho_wire),
            "mean_rho_dual_full": _group_means(rho_dual_full),
        },
        "maya_and_novelty": {
            "mean_d_novel_combined": _group_means(d_novel_combined),
            "mean_maya_multiplicative": _group_means(maya_mult),
            "mean_maya_additive": _group_means(maya_add),
            "std_maya_multiplicative": float(np.std(maya_mult)),
            "std_maya_additive": float(np.std(maya_add)),
        },
        "aggregator_inversions_broken_over_high_craft": {
            "monotonic_lexicographic": _inversions(score_mono, hc_mask, cb_mask),
            "hard_filter": _inversions(score_hard, hc_mask, cb_mask),
            "buggy_unclipped_gate_negative_stress": _inversions(score_buggy, hc_mask, cb_mask),
            "monotonic_broken_mean": float(np.mean(score_mono[cb_mask])),
            "monotonic_high_craft_mean": float(np.mean(score_mono[hc_mask])),
            "monotonic_outlier_mean": float(np.mean(score_mono[out_mask])),
            "monotonic_ai_slop_mean": float(np.mean(score_mono[slop_mask])),
        },
        "per_page": [
            {
                "id": entry["id"],
                "group": entry["group"],
                "v_det": float(v_det[i]),
                "n_findings": int(loupe_results[i]["n_findings"]),
                "hard_fail": bool(loupe_results[i]["hard_fail"]),
                "passed": bool(passed[i]),
                "rho_rgb": float(rho_rgb[i]),
                "rho_wire": float(rho_wire[i]),
                "rho_dual_full": float(rho_dual_full[i]),
                "d_novel": float(d_novel_combined[i]),
                "u_maya_mult": float(maya_mult[i]),
                "u_maya_add": float(maya_add[i]),
                "score_mono": float(score_mono[i]),
                "score_hard": float(score_hard[i]),
            }
            for i, entry in enumerate(manifest)
        ],
    }

    print("\n=== Pilot 0C Summary ===")
    print("loupe V_det mean by group:", json.dumps(results["loupe_vdet"]["mean_by_group"]))
    print("loupe pass_rate by group:", json.dumps(results["loupe_vdet"]["pass_rate_by_group"]))
    print(f"V_det AUROC (high_craft vs broken): {auroc_vdet_hc_cb:.4f}")
    print(f"V_det AUROC (high_craft vs broken+outlier): {auroc_vdet_clean_bad:.4f}")
    print("\nSlop detection AUROC (ai_slop vs high_craft):")
    print(f"  RGB SigLIP only     : {auroc_slop_rgb:.4f}")
    print(f"  Wireframe DINOv2    : {auroc_slop_wire:.4f}")
    print(f"  Dual visual only    : {auroc_slop_dual_vis:.4f}")
    print(f"  Dual full (+DOM/pal): {auroc_slop_dual_full:.4f}")
    print("\nd_novel mean by group:", json.dumps(results["maya_and_novelty"]["mean_d_novel_combined"]))
    print("U_MAYA mult mean:", json.dumps(results["maya_and_novelty"]["mean_maya_multiplicative"]))
    print("U_MAYA add mean:", json.dumps(results["maya_and_novelty"]["mean_maya_additive"]))
    print("Inversions (broken > high_craft):", json.dumps(results["aggregator_inversions_broken_over_high_craft"]))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
