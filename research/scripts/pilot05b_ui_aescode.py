"""Pilot 0.5B: Real AesCode-358K UI slice + loupe + CUDA Dual-View slop audit.

Parses sequential valid entries (no cherry-picking) from streamed prefixes of
SamuelBang/AesCode-358K:
- 25 real LLM-generated websites (`general_website1_head.json`)
- 15 real LLM-generated UI components (`ui_component_head.json`)
Contrasted against the 6 curated non-Tailwind distinct pages from Pilot 0C.
"""

from __future__ import annotations

import json
import re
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
SLICE_DIR = REPO_ROOT / "planish" / "data" / "aescode_slice"
CURATED_DIR = REPO_ROOT / "planish" / "data" / "ui_pilot"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot05b_ui_aescode.json"
DINO_MODEL = "facebook/dinov2-small"
SIGLIP_MODEL = "google/siglip-base-patch16-224"


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"device=cuda gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")
        return device
    print(f"WARNING: device=cpu torch={torch.__version__} (CUDA unavailable)")
    return torch.device("cpu")


def _parse_json_prefix(path: Path, limit: int) -> list[dict[str, object]]:
    decoder = json.JSONDecoder()
    raw = path.read_text(encoding="utf-8", errors="replace").lstrip()
    position = 1 if raw.startswith("[") else 0
    entries: list[dict[str, object]] = []
    while position < len(raw) and len(entries) < limit:
        while position < len(raw) and raw[position] in " \r\n\t,":
            position += 1
        if position >= len(raw) or raw[position] == "]":
            break
        try:
            obj, end_pos = decoder.raw_decode(raw, position)
            position = end_pos
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and isinstance(obj.get("html"), str) and len(obj["html"]) > 200:
            entries.append(obj)
    return entries


def _cliche_tokens(html_text: str) -> dict[str, bool]:
    lower = html_text.lower()
    return {
        "tailwindcss": "tailwindcss" in lower,
        "inter_font": bool(re.search(r"font-family:[^;]*inter|family=inter", lower)),
        "indigo_purple_violet": bool(re.search(r"#6366f1|#8b5cf6|#a855f7|indigo-|purple-|violet-", lower)),
        "dark_slate": bool(re.search(r"#0f172a|#1e293b|slate-900|slate-800", lower)),
        "gradient": bool(re.search(r"linear-gradient|radial-gradient|bg-gradient", lower)),
        "grid_3col": bool(re.search(r"grid-cols-3|repeat\(3", lower)),
        "pill_radius": bool(re.search(r"rounded-full|999px|9999px", lower)),
        "rounded_card": bool(re.search(r"rounded-xl|rounded-2xl|border-radius:\s*(?:1[2-9]|2[0-9])px", lower)),
    }


def _collect_nested_loupe_findings(payload: dict[str, object]) -> dict[str, object]:
    normalized: list[dict[str, object]] = []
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
                        normalized.append(entry)
    return compute_loupe_vdet({"findings": normalized})


def _run_loupe(html_path: Path, proof_dir: Path) -> tuple[dict[str, object] | None, Path | None, str | None]:
    desktop_png = proof_dir / "desktop-light.png"
    json_cache = proof_dir / "loupe_report.json"
    if desktop_png.exists() and json_cache.exists():
        return json.loads(json_cache.read_text(encoding="utf-8")), desktop_png, None

    proof_dir.mkdir(parents=True, exist_ok=True)
    command = [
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
        "--wait",
        "600",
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
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        return None, None, "timeout"

    raw = completed.stdout.strip()
    if not raw:
        return None, None, f"empty_stdout: {completed.stderr[:160]}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, None, f"json_error: {error}"
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not desktop_png.exists():
        return payload, None, "missing_png"
    return payload, desktop_png, None


@torch.no_grad()
def _encode_dinov2(images: list[Image.Image], device: torch.device) -> np.ndarray:
    print(f"Encoding {len(images)} wireframe renders with {DINO_MODEL} on {device}...")
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    model.eval()
    inputs = processor(images=images, return_tensors="pt").to(device)
    outputs = model(**inputs)
    cls_emb = torch.nn.functional.normalize(outputs.last_hidden_state[:, 0].float(), p=2, dim=1)
    result = cls_emb.cpu().numpy().astype(np.float32)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


@torch.no_grad()
def _encode_siglip(images: list[Image.Image], device: torch.device) -> np.ndarray:
    print(f"Encoding {len(images)} RGB renders with {SIGLIP_MODEL} on {device}...")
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
    normed = torch.nn.functional.normalize(vision_out.float(), p=2, dim=1)
    result = normed.cpu().numpy().astype(np.float32)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, weight: float) -> np.ndarray:
    p_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    s_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([p_norm, weight * s_norm])


def _mean_intragroup_cosine(embeddings: np.ndarray, mask: np.ndarray) -> float:
    sub = embeddings[mask]
    if len(sub) < 2:
        return 0.0
    norms = np.linalg.norm(sub, axis=1, keepdims=True) + 1e-8
    unit = sub / norms
    sim = unit @ unit.T
    tri = sim[np.triu_indices(len(unit), k=1)]
    return float(np.mean(tri))


def _canonical_novelty(embeddings: np.ndarray, canon_mask: np.ndarray, k_neighbors: int = 2) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    unit = embeddings / norms
    canon_unit = unit[canon_mask]
    sim = unit @ canon_unit.T
    canon_indices = np.where(canon_mask)[0]
    for col_index, row_index in enumerate(canon_indices):
        sim[row_index, col_index] = -1.0
    k_use = min(k_neighbors, max(1, canon_unit.shape[0] - 1))
    top_k = np.sort(sim, axis=1)[:, -k_use:]
    return (1.0 - np.clip(np.mean(top_k, axis=1), 0.0, 1.0)).astype(np.float64)


def main() -> None:
    device = _get_device()
    pages_dir = SLICE_DIR / "pages"
    proofs_dir = SLICE_DIR / "proofs"
    pages_dir.mkdir(parents=True, exist_ok=True)

    web_entries = _parse_json_prefix(SLICE_DIR / "general_website1_head.json", limit=25)
    comp_entries = _parse_json_prefix(SLICE_DIR / "ui_component_head.json", limit=15)
    print(f"Loaded {len(web_entries)} real AesCode websites + {len(comp_entries)} UI components")

    manifest: list[dict[str, object]] = []
    for position, entry in enumerate(web_entries):
        item_id = f"aes_web_{position:02d}"
        html_path = pages_dir / f"{item_id}.html"
        html_path.write_text(str(entry["html"]), encoding="utf-8")
        tokens = _cliche_tokens(str(entry["html"]))
        manifest.append(
            {
                "id": item_id,
                "group": "aescode_website",
                "source_id": entry.get("id"),
                "path": str(html_path),
                "tokens": tokens,
                "cliche_count": int(sum(tokens.values())),
            }
        )
    for position, entry in enumerate(comp_entries):
        item_id = f"aes_comp_{position:02d}"
        html_path = pages_dir / f"{item_id}.html"
        html_path.write_text(str(entry["html"]), encoding="utf-8")
        tokens = _cliche_tokens(str(entry["html"]))
        manifest.append(
            {
                "id": item_id,
                "group": "aescode_component",
                "source_id": entry.get("id"),
                "path": str(html_path),
                "tokens": tokens,
                "cliche_count": int(sum(tokens.values())),
            }
        )

    curated_files = sorted(CURATED_DIR.glob("craft_0*.html"))
    for path in curated_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        tokens = _cliche_tokens(text)
        manifest.append(
            {
                "id": path.stem,
                "group": "curated_distinct",
                "source_id": path.stem,
                "path": str(path),
                "tokens": tokens,
                "cliche_count": int(sum(tokens.values())),
            }
        )

    # Real HTML cliché token prevalence across the 40 AesCode pages ONLY.
    aes_only = [item for item in manifest if item["group"] != "curated_distinct"]
    token_keys = list(aes_only[0]["tokens"].keys())
    token_prevalence = {
        key: float(np.mean([1.0 if item["tokens"][key] else 0.0 for item in aes_only]))
        for key in token_keys
    }
    print("\n=== Real AesCode-358K (n=40) Token Prevalence ===")
    print(json.dumps(token_prevalence, indent=2))

    # Render & inspect with real loupe CLI.
    valid_records: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    blank_count = 0
    rgb_images: list[Image.Image] = []
    wire_images: list[Image.Image] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []
    finding_kind_totals: dict[str, int] = {}

    for item in manifest:
        html_path = Path(str(item["path"]))
        proof_dir = proofs_dir / str(item["id"])
        payload, png_path, error_msg = _run_loupe(html_path, proof_dir)
        if error_msg is not None or payload is None or png_path is None:
            errors.append({"id": item["id"], "group": item["group"], "error": error_msg})
            print(f"  [ERR] {item['id']:22s} ({item['group']}): {error_msg}")
            continue
        with Image.open(png_path) as raw_img:
            rgb = raw_img.convert("RGB").copy()
        rgb_std = float(np.std(np.asarray(rgb, dtype=np.float32)))
        is_blank = rgb_std < 3.0
        if is_blank:
            blank_count += 1
        craft = _collect_nested_loupe_findings(payload)
        for kind, count in craft["category_counts"].items():
            if item["group"] != "curated_distinct":
                finding_kind_totals[kind] = finding_kind_totals.get(kind, 0) + int(count)
        valid_records.append({**item, **craft, "rgb_std": rgb_std, "is_blank": is_blank})
        rgb_images.append(rgb)
        wire_images.append(make_wireframe_view(rgb))
        palettes.append(extract_palette_moments(rgb))
        dom_stats.append(extract_html_structural_stats(html_path))
        print(
            f"  {item['id']:22s} [{item['group']:17s}] v_det={craft['v_det']:.3f} "
            f"pass={str(craft['passed']):5s} findings={craft['n_findings']:2d} "
            f"cliche={item['cliche_count']} blank={is_blank}"
        )

    # Encode cleanly rendered non-blank pages on CUDA.
    keep_indices = [position for position, rec in enumerate(valid_records) if not rec["is_blank"]]
    kept = [valid_records[position] for position in keep_indices]
    kept_rgb = [rgb_images[position] for position in keep_indices]
    kept_wire = [wire_images[position] for position in keep_indices]
    dom_mat = np.vstack([dom_stats[position] for position in keep_indices])
    pal_mat = np.vstack([palettes[position] for position in keep_indices])

    dino_wire = _encode_dinov2(kept_wire, device)
    siglip_rgb = _encode_siglip(kept_rgb, device)
    phi_struct_full = _unit_concat(dino_wire, dom_mat, weight=0.75)
    phi_surf_full = _unit_concat(siglip_rgb, pal_mat, weight=0.35)

    groups = np.array([rec["group"] for rec in kept])
    aes_mask = groups != "curated_distinct"
    web_mask = groups == "aescode_website"
    cur_mask = groups == "curated_distinct"
    v_det = np.array([float(rec["v_det"]) for rec in kept], dtype=np.float64)
    passed = np.array([bool(rec["passed"]) for rec in kept])
    cliche_counts = np.array([int(rec["cliche_count"]) for rec in kept], dtype=np.float64)

    rho_rgb = quantile_knn_density(siglip_rgb, k_neighbors=3)
    rho_wire = quantile_knn_density(dino_wire, k_neighbors=3)
    rho_dual_vis = np.maximum(rho_wire, rho_rgb)
    rho_dual_full = np.maximum(
        quantile_knn_density(phi_struct_full, k_neighbors=3),
        quantile_knn_density(phi_surf_full, k_neighbors=3),
    )

    # (a) Real AesCode vs curated_distinct separation
    y_aes = aes_mask.astype(int)
    auroc_aes_vs_cur = {
        "rgb_siglip": float(roc_auc_score(y_aes, rho_rgb)),
        "wireframe_dinov2": float(roc_auc_score(y_aes, rho_wire)),
        "dual_visual": float(roc_auc_score(y_aes, rho_dual_vis)),
        "dual_full_dom_palette": float(roc_auc_score(y_aes, rho_dual_full)),
    }

    intragroup_sim = {
        "rgb_siglip": {
            "aescode_website": _mean_intragroup_cosine(siglip_rgb, web_mask),
            "aescode_all": _mean_intragroup_cosine(siglip_rgb, aes_mask),
            "curated_distinct": _mean_intragroup_cosine(siglip_rgb, cur_mask),
        },
        "wireframe_dinov2": {
            "aescode_website": _mean_intragroup_cosine(dino_wire, web_mask),
            "aescode_all": _mean_intragroup_cosine(dino_wire, aes_mask),
            "curated_distinct": _mean_intragroup_cosine(dino_wire, cur_mask),
        },
    }

    # (b) WITHIN real AesCode-358K ONLY: gradient+card cliché vs non-cliché
    aes_cliche_flag = np.array(
        [
            bool(rec["tokens"]["gradient"]) and (bool(rec["tokens"]["grid_3col"]) or bool(rec["tokens"]["rounded_card"]))
            for rec in kept
            if rec["group"] != "curated_distinct"
        ],
        dtype=int,
    )
    within_aes_metrics: dict[str, object] = {
        "n_aes_rendered": int(aes_mask.sum()),
        "n_cliche_gradient_card": int(np.sum(aes_cliche_flag == 1)),
        "n_non_cliche": int(np.sum(aes_cliche_flag == 0)),
    }
    if 0 < np.sum(aes_cliche_flag) < len(aes_cliche_flag):
        # Compute kNN strictly inside AesCode subset so curated pages cannot leak in.
        aes_indices = np.where(aes_mask)[0]
        rho_in_rgb = quantile_knn_density(siglip_rgb[aes_indices], k_neighbors=3)
        rho_in_wire = quantile_knn_density(dino_wire[aes_indices], k_neighbors=3)
        rho_in_dual = np.maximum(rho_in_rgb, rho_in_wire)
        rho_in_full = np.maximum(
            quantile_knn_density(phi_struct_full[aes_indices], k_neighbors=3),
            quantile_knn_density(phi_surf_full[aes_indices], k_neighbors=3),
        )
        within_aes_metrics["auroc_cliche_vs_non_cliche"] = {
            "rgb_siglip": float(roc_auc_score(aes_cliche_flag, rho_in_rgb)),
            "wireframe_dinov2": float(roc_auc_score(aes_cliche_flag, rho_in_wire)),
            "dual_visual": float(roc_auc_score(aes_cliche_flag, rho_in_dual)),
            "dual_full_dom_palette": float(roc_auc_score(aes_cliche_flag, rho_in_full)),
        }

    # MAYA & Aggregator check on real AesCode failing vs passing craft.
    d_novel = 0.5 * (
        _canonical_novelty(siglip_rgb, cur_mask, k_neighbors=2)
        + _canonical_novelty(phi_struct_full, cur_mask, k_neighbors=2)
    )
    maya_mult = maya_utility_multiplicative(d_novel, 0.40, rho_dual_full, 0.0, 0.0)
    maya_add = maya_utility_additive(d_novel, 0.40, rho_dual_full, 0.0, 0.0)
    u_taste_neutral = np.full(len(kept), 0.5, dtype=np.float64)
    score_mono = monotonic_lexicographic_score(v_det, u_taste_neutral, maya_mult, tau_c=0.75)
    score_hard = hard_filter_score(v_det, u_taste_neutral, maya_mult, tau_c=0.75)

    real_fail_mask = aes_mask & (v_det < 0.75)
    real_pass_mask = aes_mask & (v_det >= 0.90)
    mono_inversions = int(sum(1 for neg_val in score_mono[real_fail_mask] for pos_val in score_mono[real_pass_mask] if neg_val > pos_val))
    hard_inversions = int(sum(1 for neg_val in score_hard[real_fail_mask] for pos_val in score_hard[real_pass_mask] if neg_val > pos_val))

    aes_pass_rate = float(np.mean(passed[aes_mask])) if np.any(aes_mask) else 0.0
    output = {
        "dataset": "SamuelBang/AesCode-358K (sequential streamed prefix)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "models": {"struct": DINO_MODEL, "surf": SIGLIP_MODEL},
        "n_attempted_total": len(manifest),
        "n_aescode_attempted": len(aes_only),
        "n_errors": len(errors),
        "errors": errors,
        "n_blank": int(blank_count),
        "n_rendered_non_blank": int(len(kept)),
        "token_prevalence_aescode_40": token_prevalence,
        "loupe_aescode_summary": {
            "pass_rate_non_blank": aes_pass_rate,
            "v_det_mean": float(np.mean(v_det[aes_mask])),
            "v_det_median": float(np.median(v_det[aes_mask])),
            "v_det_min": float(np.min(v_det[aes_mask])),
            "n_fail_lt_075": int(np.sum(real_fail_mask)),
            "n_pass_ge_090": int(np.sum(real_pass_mask)),
            "finding_kind_totals": finding_kind_totals,
        },
        "auroc_aescode_vs_curated": auroc_aes_vs_cur,
        "intragroup_cosine_similarity": intragroup_sim,
        "within_aescode_only": within_aes_metrics,
        "maya_and_aggregator_real": {
            "maya_mult_std_aes": float(np.std(maya_mult[aes_mask])),
            "maya_add_std_aes": float(np.std(maya_add[aes_mask])),
            "maya_mult_cliche_corr": float(np.corrcoef(maya_mult[aes_mask], cliche_counts[aes_mask])[0, 1]),
            "maya_add_cliche_corr": float(np.corrcoef(maya_add[aes_mask], cliche_counts[aes_mask])[0, 1]),
            "mono_inversions_fail_over_pass": mono_inversions,
            "hard_inversions_fail_over_pass": hard_inversions,
        },
    }

    print("\n=== Pilot 0.5B Real AesCode-358K Summary ===")
    print(f"Rendered non-blank: {len(kept)}/{len(manifest)} (errors={len(errors)}, blank={blank_count})")
    print("loupe AesCode summary:", json.dumps(output["loupe_aescode_summary"], indent=2))
    print("AUROC (real AesCode vs curated_distinct):", json.dumps(auroc_aes_vs_cur, indent=2))
    print("Intragroup cosine similarity:", json.dumps(intragroup_sim, indent=2))
    print("Within AesCode-358K only:", json.dumps(within_aes_metrics, indent=2))
    print("MAYA & aggregator (real AesCode):", json.dumps(output["maya_and_aggregator_real"], indent=2))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
