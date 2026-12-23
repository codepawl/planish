"""Phase 2C.2: Surf-anchored pluralistic 10-designer TASTE + scaled arena-webdev-preferences.

Key design:
1. Initializes `taste_proj.weight` (32 x 1174) on the `phi_surf` block (`[:, 394:]`)
   using an orthonormal basis of strongly regularized (`C=0.005`) train-only directions
   (`w_cons` + 10 evaluator `w_u` + `w_webdev` + residual PCA of train `phi_surf`).
2. Trains all K=5 ensemble members coherently against ONE shared training-only preference
   coordinate frame (`shared_pref_vec + centered(delta_pref_raw[evaluator_idx])`), with
   subspace anchoring, structural isolation (`taste_proj[:, :struct_dim]`), and strong
   `cb_taste_inv` to preserve Phase 2A Craft/Taste disentanglement.
3. Audits Phase 2B's legacy `prompt_id` split leakage (160 disjoint image components
   shared across 4-5 dimensions) and runs primary training/evaluation strictly on an
   image-disjoint `image_group_id` split (0% image overlap).

Keeps `PlanishUIHead`, `PlanishUIEnsemble`, and safetensors format 100% backward-compatible.
"""

from __future__ import annotations

import collections
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoImageProcessor, AutoModel

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.model import (
    PlanishUIEnsemble,
    load_ensemble_safetensors,
    save_ensemble_safetensors,
)
from planish.ui_features import (
    compute_loupe_vdet,
    extract_html_structural_stats,
    extract_palette_moments,
    make_wireframe_view,
)

AES_DIR = REPO_ROOT / "data" / "aescode_slice"
CAL_DIR = REPO_ROOT / "fixtures" / "calibration"
P2A_DIR = REPO_ROOT / "data" / "phase2a_cf"
P2A_EMBS = P2A_DIR / "phase2a_dual_embs.npz"
WEBDEV_DIR = REPO_ROOT / "data" / "webdev_arena"
WEBDEV_MANIFEST = WEBDEV_DIR / "built_manifest.json"
WEBDEV_EMBS = WEBDEV_DIR / "webdev_dual_embs.npz"
TASTE_DIR = REPO_ROOT / "data" / "taste"
TASTE_EMBS = TASTE_DIR / "taste_dual_embs.npz"
ACTIVE_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
EXP_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_phase2c_exp.safetensors"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase2c_pluralistic_taste.json"

DINO_MODEL = "facebook/dinov2-small"
SIGLIP_MODEL = "google/siglip-base-patch16-224"
SEED = 42
TASTE_DIM = 32
HIDDEN_DIM = 64
NUM_MEMBERS = 5


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"device=cuda gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")
        return device
    print(f"WARNING: device=cpu torch={torch.__version__}")
    return torch.device("cpu")


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, weight: float) -> np.ndarray:
    primary_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    secondary_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([primary_norm, weight * secondary_norm]).astype(np.float32)


def _mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, object]:
    mask_a = np.asarray(correct_a, dtype=bool)
    mask_b = np.asarray(correct_b, dtype=bool)
    a_only = int(np.sum(mask_a & ~mask_b))
    b_only = int(np.sum(~mask_a & mask_b))
    total = a_only + b_only
    if total == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    test_result = binomtest(a_only, n=total, p=0.5)  # house-lint-disable-line code/no-abbreviated-name -- scipy binomtest keyword
    return {"a_only": a_only, "b_only": b_only, "p_value": float(test_result.pvalue)}


@torch.no_grad()
def _encode_dual_views(
    png_paths: list[Path],
    html_paths: list[Path | None],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_images: list[Image.Image] = []
    wire_images: list[Image.Image] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []
    for png_path, html_path in zip(png_paths, html_paths):
        with Image.open(png_path) as raw_image:
            rgb_image = raw_image.convert("RGB").copy()
        rgb_images.append(rgb_image)
        wire_images.append(make_wireframe_view(rgb_image))
        palettes.append(extract_palette_moments(rgb_image))
        if html_path is not None and html_path.is_file():
            dom_stats.append(extract_html_structural_stats(html_path))
        else:
            dom_stats.append(np.zeros(10, dtype=np.float32))

    print(f"Encoding {len(rgb_images)} renders with {DINO_MODEL} on {device}...")
    dino_processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    dino_model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    dino_model.eval()
    dino_chunks: list[np.ndarray] = []
    for start in range(0, len(wire_images), batch_size):
        inputs = dino_processor(images=wire_images[start : start + batch_size], return_tensors="pt").to(device)
        cls_tensor = functional.normalize(
            dino_model(**inputs).last_hidden_state[:, 0].float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch normalize keyword
            dim=1,
        )
        dino_chunks.append(cls_tensor.cpu().numpy().astype(np.float32))
    del dino_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Encoding {len(rgb_images)} renders with {SIGLIP_MODEL} on {device}...")
    siglip_processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL)
    siglip_model = AutoModel.from_pretrained(SIGLIP_MODEL).to(device)
    siglip_model.eval()
    siglip_chunks: list[np.ndarray] = []
    for start in range(0, len(rgb_images), batch_size):
        inputs = siglip_processor(images=rgb_images[start : start + batch_size], return_tensors="pt").to(device)
        vision_out = siglip_model.get_image_features(**inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
        normed = functional.normalize(
            vision_out.float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch normalize keyword
            dim=1,
        )
        siglip_chunks.append(normed.cpu().numpy().astype(np.float32))
    del siglip_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        np.vstack(dino_chunks),
        np.vstack(siglip_chunks),
        np.vstack(dom_stats),
        np.vstack(palettes),
    )


def _cliche_label(html_path: Path) -> int:
    lower = html_path.read_text(encoding="utf-8", errors="replace").lower()
    has_gradient = ("linear-gradient" in lower) or ("radial-gradient" in lower) or ("bg-gradient" in lower)
    has_grid = ("grid-cols-3" in lower) or ("repeat(3" in lower)
    has_rounded = ("rounded-xl" in lower) or ("rounded-2xl" in lower)
    return 1 if (has_gradient and (has_grid or has_rounded)) else 0


def _load_phase2a_state() -> dict[str, object]:
    """Reconstruct exact Phase 2A v2 ordering, splits (train/val/test), and dual embeddings."""
    base_pages_dir = AES_DIR / "pages"
    base_proofs_dir = AES_DIR / "proofs"
    cf_html_dir = P2A_DIR / "html"
    cf_proofs_dir = P2A_DIR / "proofs"

    items: list[dict[str, object]] = []
    for html_path in sorted(base_pages_dir.glob("aes_*.html")):
        group = "aescode_website" if html_path.stem.startswith("aes_web_") else "aescode_component"
        items.append(
            {
                "id": html_path.stem,
                "group": group,
                "parent_id": html_path.stem,
                "path": html_path,
                "proof_dir": base_proofs_dir / html_path.stem,
                "cliche": _cliche_label(html_path),
            }
        )
    for html_path in sorted(CAL_DIR.glob("*.html")):
        item_id = f"cal_{html_path.stem}"
        items.append(
            {
                "id": item_id,
                "group": "calibration_clean",
                "parent_id": item_id,
                "path": html_path,
                "proof_dir": base_proofs_dir / item_id,
                "cliche": _cliche_label(html_path),
            }
        )

    clean_parent_ids: list[str] = []
    for item in items:
        report_path = Path(item["proof_dir"]) / "loupe_report.json"
        png_path = Path(item["proof_dir"]) / "desktop-light.png"
        if not report_path.exists() or not png_path.exists():
            continue
        craft = compute_loupe_vdet(json.loads(report_path.read_text(encoding="utf-8")))
        if float(craft["v_det"]) >= 0.85:
            with Image.open(png_path) as raw_image:
                if float(np.std(np.asarray(raw_image.convert("RGB"), dtype=np.float32))) >= 3.0:
                    clean_parent_ids.append(str(item["id"]))

    cf_specs: list[tuple[str, str, str]] = []
    for parent_id in clean_parent_ids:
        for kind in (0, 1):
            craft_break_id = f"p2_cb{kind}_{parent_id}"
            items.append(
                {
                    "id": craft_break_id,
                    "group": "cf_craft_break",
                    "parent_id": parent_id,
                    "path": cf_html_dir / f"{craft_break_id}.html",
                    "proof_dir": cf_proofs_dir / craft_break_id,
                    "cliche": _cliche_label(cf_html_dir / f"{craft_break_id}.html"),
                }
            )
            cf_specs.append(("craft_break", parent_id, craft_break_id))
        for shift_index in (0, 1):
            style_shift_id = f"p2_ss{shift_index}_{parent_id}"
            items.append(
                {
                    "id": style_shift_id,
                    "group": "cf_style_shift",
                    "parent_id": parent_id,
                    "path": cf_html_dir / f"{style_shift_id}.html",
                    "proof_dir": cf_proofs_dir / style_shift_id,
                    "cliche": _cliche_label(cf_html_dir / f"{style_shift_id}.html"),
                }
            )
            cf_specs.append(("style_shift", parent_id, style_shift_id))

    kept_records: list[dict[str, object]] = []
    dom_stats: list[np.ndarray] = []
    palettes: list[np.ndarray] = []
    for item in items:
        report_path = Path(item["proof_dir"]) / "loupe_report.json"
        png_path = Path(item["proof_dir"]) / "desktop-light.png"
        if not report_path.exists() or not png_path.exists():
            continue
        with Image.open(png_path) as raw_image:
            rgb_image = raw_image.convert("RGB").copy()
        if float(np.std(np.asarray(rgb_image, dtype=np.float32))) < 3.0:
            continue
        craft = compute_loupe_vdet(json.loads(report_path.read_text(encoding="utf-8")))
        kept_records.append({**item, "v_det": float(craft["v_det"])})
        dom_stats.append(extract_html_structural_stats(Path(item["path"])))
        palettes.append(extract_palette_moments(rgb_image))

    order = np.argsort([str(record["id"]) for record in kept_records])
    kept_records = [kept_records[int(position)] for position in order]
    dom_matrix = np.vstack([dom_stats[int(position)] for position in order])
    palette_matrix = np.vstack([palettes[int(position)] for position in order])

    cached = np.load(P2A_EMBS)
    dino_wire = cached["dino_wire"]
    siglip_rgb = cached["siglip_rgb"]
    if len(dino_wire) != len(kept_records):
        raise RuntimeError(f"Phase 2A cache mismatch: {len(dino_wire)} vs {len(kept_records)}")

    id_to_index = {str(record["id"]): position for position, record in enumerate(kept_records)}
    v_det = np.array([float(record["v_det"]) for record in kept_records], dtype=np.float32)
    groups = np.array([str(record["group"]) for record in kept_records])
    parent_ids = np.array([str(record["parent_id"]) for record in kept_records])
    slop_labels = np.array([float(record["cliche"]) for record in kept_records], dtype=np.float32)

    valid_craft_break: list[tuple[int, int]] = []
    valid_style_shift: list[tuple[int, int]] = []
    for kind, parent_id, clone_id in cf_specs:
        if parent_id not in id_to_index or clone_id not in id_to_index:
            continue
        src_index, dst_index = id_to_index[parent_id], id_to_index[clone_id]
        if kind == "craft_break" and (v_det[src_index] - v_det[dst_index]) >= 0.15:
            valid_craft_break.append((src_index, dst_index))
        elif kind == "style_shift" and abs(v_det[src_index] - v_det[dst_index]) <= 0.15:
            valid_style_shift.append((src_index, dst_index))

    phi_struct = _unit_concat(dino_wire, dom_matrix, weight=0.75)
    phi_surf = _unit_concat(siglip_rgb, palette_matrix, weight=0.35)

    outer = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    train_idx, temp_idx = next(outer.split(phi_struct, v_det, groups=parent_ids))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(inner.split(phi_struct[temp_idx], v_det[temp_idx], groups=parent_ids[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    test_set = set(test_idx.tolist())
    clean_groups = ["aescode_website", "aescode_component", "calibration_clean"]
    slop_train_idx = train_idx[np.isin(groups[train_idx], clean_groups)]
    slop_val_idx = val_idx[np.isin(groups[val_idx], clean_groups)]

    return {
        "phi_struct": phi_struct,
        "phi_surf": phi_surf,
        "v_det": v_det,
        "slop_labels": slop_labels,
        "groups": groups,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "slop_train_idx": slop_train_idx,
        "slop_val_idx": slop_val_idx,
        "craft_break_train": [(src, dst) for src, dst in valid_craft_break if src in train_set and dst in train_set],
        "style_shift_train": [(src, dst) for src, dst in valid_style_shift if src in train_set and dst in train_set],
        "craft_break_val": [(src, dst) for src, dst in valid_craft_break if src in val_set and dst in val_set],
        "style_shift_val": [(src, dst) for src, dst in valid_style_shift if src in val_set and dst in val_set],
        "craft_break_test": [(src, dst) for src, dst in valid_craft_break if src in test_set and dst in test_set],
        "style_shift_test": [(src, dst) for src, dst in valid_style_shift if src in test_set and dst in test_set],
    }


def _evaluate_phase2a_metrics(
    ensemble: PlanishUIEnsemble,
    phase2a_state: dict[str, object],
    device: torch.device,
    *,
    split: str = "test",
) -> dict[str, object]:
    phi_struct_t = torch.tensor(phase2a_state["phi_struct"], dtype=torch.float32, device=device)
    phi_surf_t = torch.tensor(phase2a_state["phi_surf"], dtype=torch.float32, device=device)
    with torch.no_grad():
        craft_mean, craft_std, taste_mean, slop_mean = ensemble.predict(phi_struct_t, phi_surf_t)
    craft_np = craft_mean.cpu().numpy()
    std_np = craft_std.cpu().numpy()
    taste_np = taste_mean.cpu().numpy()
    slop_np = slop_mean.cpu().numpy()

    v_det = phase2a_state["v_det"]
    slop_labels = phase2a_state["slop_labels"]
    groups = phase2a_state["groups"]
    eval_idx = phase2a_state[f"{split}_idx"]
    craft_break_pairs = phase2a_state[f"craft_break_{split}"]
    style_shift_pairs = phase2a_state[f"style_shift_{split}"]

    craft_mae = float(np.mean(np.abs(craft_np[eval_idx] - v_det[eval_idx])))
    binary_pass = (v_det[eval_idx] >= 0.75).astype(int)
    craft_auroc = float(roc_auc_score(binary_pass, craft_np[eval_idx]))

    craft_break_dists = [1.0 - float(np.dot(taste_np[src], taste_np[dst])) for src, dst in craft_break_pairs]
    style_shift_craft_diffs = [abs(float(craft_np[src] - craft_np[dst])) for src, dst in style_shift_pairs]
    style_shift_dists = [1.0 - float(np.dot(taste_np[src], taste_np[dst])) for src, dst in style_shift_pairs]
    cb_taste_mean = float(np.mean(craft_break_dists)) if craft_break_dists else 0.0
    ss_taste_mean = float(np.mean(style_shift_dists)) if style_shift_dists else 0.0
    disentangle_ratio = float(ss_taste_mean / (cb_taste_mean + 0.05))

    aes_eval = eval_idx[np.isin(groups[eval_idx], ["aescode_website", "aescode_component"])]
    slop_within_aes = float(roc_auc_score(slop_labels[aes_eval].astype(int), slop_np[aes_eval]))

    aes_mask = np.isin(groups, ["aescode_website", "aescode_component"])
    cal_mask = groups == "calibration_clean"
    return {
        "split": split,
        "craft_mae": craft_mae,
        "craft_auroc_ge_075": craft_auroc,
        "cb_n": len(craft_break_pairs),
        "cb_taste_dist": cb_taste_mean,
        "ss_n": len(style_shift_pairs),
        "ss_craft_diff": float(np.mean(style_shift_craft_diffs)) if style_shift_craft_diffs else 0.0,
        "ss_taste_dist": ss_taste_mean,
        "disentanglement_ratio": disentangle_ratio,
        "slop_auroc_within_aes": slop_within_aes,
        "uncertainty_mean_aes": float(np.mean(std_np[aes_mask])),
        "uncertainty_mean_cal": float(np.mean(std_np[cal_mask])),
    }


def _passes_p2a_guardrails(
    metrics: dict[str, object],
    *,
    check_uncertainty: bool = True,
    min_craft_auroc: float = 0.95,
) -> bool:
    base_ok = (
        float(metrics["craft_auroc_ge_075"]) >= min_craft_auroc
        and float(metrics["disentanglement_ratio"]) >= 8.0
        and float(metrics["slop_auroc_within_aes"]) >= 0.94
        and float(metrics["ss_craft_diff"]) <= 0.05
    )
    if not check_uncertainty:
        return base_ok
    return base_ok and (float(metrics["uncertainty_mean_aes"]) > float(metrics["uncertainty_mean_cal"]))


def _load_webdev_data(device: torch.device) -> dict[str, object]:
    manifest = json.loads(WEBDEV_MANIFEST.read_text(encoding="utf-8"))
    pairs = list(manifest["pairs"])
    if not pairs:
        raise RuntimeError(f"No usable pairs found in {WEBDEV_MANIFEST}")
    png_paths: list[Path] = []
    html_paths: list[Path | None] = []
    for pair in pairs:
        png_paths.append(Path(str(pair["a"]["png_path"])))
        html_paths.append(Path(str(pair["html_a"])))
        png_paths.append(Path(str(pair["b"]["png_path"])))
        html_paths.append(Path(str(pair["html_b"])))

    cache_key = f"webdev:{len(pairs)}:{pairs[0]['id']}:{pairs[-1]['id']}"
    use_cache = False
    if WEBDEV_EMBS.is_file():
        cached = np.load(WEBDEV_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached webdev embeddings ({len(pairs)} pairs)")
            dino_wire = cached["dino_wire"]
            siglip_rgb = cached["siglip_rgb"]
            dom_stats = cached["dom_stats"]
            palettes = cached["palettes"]
            use_cache = True
    if not use_cache:
        dino_wire, siglip_rgb, dom_stats, palettes = _encode_dual_views(png_paths, html_paths, device)
        np.savez_compressed(
            WEBDEV_EMBS,
            key=cache_key,
            dino_wire=dino_wire,
            siglip_rgb=siglip_rgb,
            dom_stats=dom_stats,
            palettes=palettes,
        )

    phi_struct = _unit_concat(dino_wire, dom_stats, weight=0.75)
    phi_surf = _unit_concat(siglip_rgb, palettes, weight=0.35)
    winners = np.array([1 if pair["winner"] == "model_a" else 0 for pair in pairs], dtype=np.int64)
    v_det_a = np.array([float(pair["a"]["v_det"]) for pair in pairs], dtype=np.float32)
    v_det_b = np.array([float(pair["b"]["v_det"]) for pair in pairs], dtype=np.float32)
    craft_matched = np.array([bool(pair["craft_matched"]) for pair in pairs], dtype=bool)
    sessions = np.array([str(pair["session_id"]) for pair in pairs])

    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_pairs, test_pairs = next(outer.split(winners, winners, groups=sessions))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    inner_tr_rel, inner_val_rel = next(inner.split(train_pairs, winners[train_pairs], groups=sessions[train_pairs]))
    inner_train_pairs = train_pairs[inner_tr_rel]
    inner_val_pairs = train_pairs[inner_val_rel]

    return {
        "n_pairs": len(pairs),
        "phi_struct": phi_struct,
        "phi_surf": phi_surf,
        "siglip_rgb": siglip_rgb,
        "winners": winners,
        "v_det_a": v_det_a,
        "v_det_b": v_det_b,
        "craft_matched": craft_matched,
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
        "inner_train_pairs": inner_train_pairs,
        "inner_val_pairs": inner_val_pairs,
    }


def _compute_image_components(frame: pd.DataFrame) -> dict[str, int]:
    adjacency: dict[str, set[str]] = collections.defaultdict(set)
    for _, group_df in frame.groupby("prompt_id"):
        group_images = sorted(set(str(path) for path in group_df["image_path"].dropna().unique()))
        for img_left in group_images:
            adjacency[img_left].update(group_images)

    image_to_component: dict[str, int] = {}
    component_id = 0
    for node in sorted(adjacency.keys()):
        if node in image_to_component:
            continue
        queue = collections.deque([node])
        image_to_component[node] = component_id
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor not in image_to_component:
                    image_to_component[neighbor] = component_id
                    queue.append(neighbor)
        component_id += 1
    return image_to_component


def _load_taste_data(device: torch.device) -> dict[str, object]:
    from huggingface_hub import hf_hub_download

    parquet_path = Path(
        hf_hub_download(
            repo_id="purvanshi/TASTE",
            filename="rankings_with_images.parquet",
            repo_type="dataset",
        )
    )
    frame = pd.read_parquet(parquet_path)
    unique_paths = sorted(set(str(path) for path in frame["image_path"].dropna().unique()))
    valid_paths: list[str] = []
    full_pngs: list[Path] = []
    for rel_path in unique_paths:
        local_path = TASTE_DIR / rel_path
        if local_path.is_file() and local_path.stat().st_size > 100:
            valid_paths.append(rel_path)
            full_pngs.append(local_path)

    cache_key = f"taste:{len(valid_paths)}"
    use_cache = False
    if TASTE_EMBS.is_file():
        cached = np.load(TASTE_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached TASTE embeddings ({len(valid_paths)} images)")
            dino_wire = cached["dino_wire"]
            siglip_rgb = cached["siglip_rgb"]
            dom_stats = cached["dom_stats"]
            palettes = cached["palettes"]
            use_cache = True
    if not use_cache:
        dino_wire, siglip_rgb, dom_stats, palettes = _encode_dual_views(
            full_pngs,
            [None] * len(full_pngs),
            device,
        )
        np.savez_compressed(
            TASTE_EMBS,
            key=cache_key,
            dino_wire=dino_wire,
            siglip_rgb=siglip_rgb,
            dom_stats=dom_stats,
            palettes=palettes,
        )

    path_to_idx = {rel_path: position for position, rel_path in enumerate(valid_paths)}
    image_to_component = _compute_image_components(frame)
    component_sizes = collections.Counter(image_to_component.values())
    print(
        f"TASTE image components: total={len(component_sizes)}, "
        f"size_dist={dict(sorted(collections.Counter(component_sizes.values()).items()))}"
    )

    evaluator_ids = sorted(set(str(entry) for entry in frame["evaluator_id"].dropna().unique()))
    evaluator_to_idx = {evaluator_id: position for position, evaluator_id in enumerate(evaluator_ids)}

    phi_struct = _unit_concat(dino_wire, dom_stats, weight=0.75)
    phi_surf = _unit_concat(siglip_rgb, palettes, weight=0.35)

    pair_records: list[tuple[int, int, str, str, str]] = []
    pair_evaluator_indices: list[int] = []
    pair_image_groups: list[int] = []
    pair_votes: dict[tuple[str, str, int, int], list[int]] = collections.defaultdict(list)
    grouped = frame.groupby(["prompt_id", "evaluator_id", "dimension"])
    for (prompt_id, evaluator_id, dimension), group_df in grouped:
        rows = [
            (int(row["rank"]), str(row["image_path"]), path_to_idx[str(row["image_path"])])
            for _, row in group_df.iterrows()
            if str(row["image_path"]) in path_to_idx and pd.notna(row["rank"])
        ]
        rows.sort(key=lambda entry: entry[0])
        eval_id_str = str(evaluator_id)
        for first in range(len(rows)):
            for second in range(first + 1, len(rows)):
                rank_a, rel_a, img_a = rows[first]
                rank_b, rel_b, img_b = rows[second]
                if rank_a == rank_b or img_a == img_b:
                    continue
                comp_a = image_to_component[rel_a]
                comp_b = image_to_component[rel_b]
                if comp_a != comp_b:
                    raise RuntimeError(f"Connected component invariant broken: {rel_a} ({comp_a}) vs {rel_b} ({comp_b})")
                pair_records.append((img_a, img_b, eval_id_str, str(prompt_id), str(dimension)))
                pair_evaluator_indices.append(evaluator_to_idx[eval_id_str])
                pair_image_groups.append(comp_a)
                low, high = (img_a, img_b) if img_a < img_b else (img_b, img_a)
                pair_votes[(str(prompt_id), str(dimension), low, high)].append(img_a)

    contested_keys = {key for key, votes in pair_votes.items() if len(set(votes)) > 1}
    is_contested = np.array(
        [(rec[3], rec[4], min(rec[0], rec[1]), max(rec[0], rec[1])) in contested_keys for rec in pair_records],
        dtype=bool,
    )
    evaluator_idx_arr = np.array(pair_evaluator_indices, dtype=np.int64)
    image_group_arr = np.array(pair_image_groups, dtype=np.int64)
    prompt_ids = np.array([rec[3] for rec in pair_records])

    # Legacy Phase 2B prompt_id split (for leakage audit ONLY).
    legacy_splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    legacy_train_idx, legacy_test_idx = next(legacy_splitter.split(np.arange(len(pair_records)), groups=prompt_ids))
    legacy_train_imgs = {pair_records[pos][0] for pos in legacy_train_idx} | {pair_records[pos][1] for pos in legacy_train_idx}
    legacy_test_imgs = {pair_records[pos][0] for pos in legacy_test_idx} | {pair_records[pos][1] for pos in legacy_test_idx}
    legacy_overlap_imgs = legacy_train_imgs & legacy_test_imgs
    legacy_leaked_pairs = sum(
        1
        for pos in legacy_test_idx
        if (pair_records[pos][0] in legacy_train_imgs or pair_records[pos][1] in legacy_train_imgs)
    )

    # Primary strict image-disjoint split (0% image overlap).
    strict_splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, test_idx = next(strict_splitter.split(np.arange(len(pair_records)), groups=image_group_arr))
    train_imgs = {pair_records[pos][0] for pos in train_idx} | {pair_records[pos][1] for pos in train_idx}
    test_imgs = {pair_records[pos][0] for pos in test_idx} | {pair_records[pos][1] for pos in test_idx}
    if train_imgs & test_imgs:
        raise RuntimeError(f"Strict image-disjoint split leaked {len(train_imgs & test_imgs)} images!")

    # Inner val split carved strictly from train_idx (also 0% image overlap).
    inner_splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    inner_tr_rel, inner_val_rel = next(inner_splitter.split(train_idx, groups=image_group_arr[train_idx]))
    inner_train_idx = train_idx[inner_tr_rel]
    inner_val_idx = train_idx[inner_val_rel]
    inner_tr_imgs = {pair_records[pos][0] for pos in inner_train_idx} | {pair_records[pos][1] for pos in inner_train_idx}
    inner_val_imgs = {pair_records[pos][0] for pos in inner_val_idx} | {pair_records[pos][1] for pos in inner_val_idx}
    if inner_tr_imgs & inner_val_imgs:
        raise RuntimeError(f"Inner image-disjoint split leaked {len(inner_tr_imgs & inner_val_imgs)} images!")

    print(
        f"TASTE leakage audit (legacy prompt_id split): "
        f"overlap_images={len(legacy_overlap_imgs)}/{len(legacy_test_imgs)} "
        f"({100.0 * len(legacy_overlap_imgs) / max(1, len(legacy_test_imgs)):.1f}%), "
        f"leaked_test_pairs={legacy_leaked_pairs}/{len(legacy_test_idx)}"
    )
    print(
        f"TASTE strict image_group_id split: total={len(pair_records)}, "
        f"train={len(train_idx)} (imgs={len(train_imgs)}), test={len(test_idx)} (imgs={len(test_imgs)}), "
        f"contested_test={int(np.sum(is_contested[test_idx]))}, "
        f"inner_train={len(inner_train_idx)}, inner_val={len(inner_val_idx)}"
    )

    return {
        "n_images": len(valid_paths),
        "n_components": len(component_sizes),
        "component_size_dist": {
            str(size): int(count)
            for size, count in sorted(collections.Counter(component_sizes.values()).items())
        },
        "evaluator_ids": evaluator_ids,
        "phi_struct": phi_struct,
        "phi_surf": phi_surf,
        "siglip_rgb": siglip_rgb,
        "pairs": pair_records,
        "evaluator_indices": evaluator_idx_arr,
        "is_contested": is_contested,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "inner_train_idx": inner_train_idx,
        "inner_val_idx": inner_val_idx,
        "legacy_train_idx": legacy_train_idx,
        "legacy_test_idx": legacy_test_idx,
        "leakage_audit": {
            "legacy_test_images_total": len(legacy_test_imgs),
            "legacy_test_images_seen_in_train": len(legacy_overlap_imgs),
            "legacy_test_image_overlap_pct": round(100.0 * len(legacy_overlap_imgs) / max(1, len(legacy_test_imgs)), 2),
            "legacy_test_pairs_total": int(len(legacy_test_idx)),
            "legacy_test_pairs_with_seen_image": int(legacy_leaked_pairs),
            "strict_test_images_total": len(test_imgs),
            "strict_test_images_seen_in_train": len(train_imgs & test_imgs),
        },
    }


def _build_surf_subspace_init(
    taste_phi_surf: np.ndarray,
    taste_pairs: list[tuple[int, int, str, str, str]],
    taste_train_indices: np.ndarray,
    webdev_phi_surf: np.ndarray,
    webdev_winners: np.ndarray,
    webdev_train_indices: np.ndarray,
    *,
    struct_dim: int,
    taste_dim: int = TASTE_DIM,
    use_pluralistic: bool = True,
    ridge_c: float = 0.005,
) -> np.ndarray:
    """Build strictly train-only orthonormal subspace init placed on the `phi_surf` block."""
    surf_dim = int(taste_phi_surf.shape[1])
    deltas_taste = np.vstack(
        [taste_phi_surf[taste_pairs[pos][0]] - taste_phi_surf[taste_pairs[pos][1]] for pos in taste_train_indices]
    )
    directions: list[np.ndarray] = [_fit_bt_vector(deltas_taste, reg_c=ridge_c)]

    if use_pluralistic:
        eval_deltas_map: dict[str, list[np.ndarray]] = collections.defaultdict(list)
        for row_idx, pair_idx in enumerate(taste_train_indices):
            eval_id = taste_pairs[pair_idx][2]
            eval_deltas_map[eval_id].append(deltas_taste[row_idx])
        for eval_id in sorted(eval_deltas_map.keys()):
            stacked = np.vstack(eval_deltas_map[eval_id])
            directions.append(_fit_bt_vector(stacked, reg_c=ridge_c))

    if len(webdev_train_indices) > 0:
        deltas_webdev = np.vstack(
            [
                (
                    webdev_phi_surf[2 * int(pos)] - webdev_phi_surf[2 * int(pos) + 1]
                    if webdev_winners[pos] == 1
                    else webdev_phi_surf[2 * int(pos) + 1] - webdev_phi_surf[2 * int(pos)]
                )
                for pos in webdev_train_indices
            ]
        )
        directions.append(_fit_bt_vector(deltas_webdev, reg_c=0.05))

    basis_sup_t, _ = np.linalg.qr(np.vstack(directions).T)
    basis_sup = basis_sup_t.T

    taste_train_imgs = sorted(
        {taste_pairs[pos][0] for pos in taste_train_indices}
        | {taste_pairs[pos][1] for pos in taste_train_indices}
    )
    webdev_train_imgs = sorted(
        {2 * int(pos) for pos in webdev_train_indices}
        | {2 * int(pos) + 1 for pos in webdev_train_indices}
    )
    bank_chunks = [taste_phi_surf[taste_train_imgs]]
    if webdev_train_imgs:
        bank_chunks.append(webdev_phi_surf[webdev_train_imgs])
    surf_train_bank = np.vstack(bank_chunks)

    surf_residual = surf_train_bank - (surf_train_bank @ basis_sup.T) @ basis_sup
    remaining_dims = taste_dim - int(basis_sup.shape[0])
    pca = PCA(n_components=remaining_dims, random_state=SEED)
    pca.fit(surf_residual)

    stacked_basis = np.vstack([basis_sup, pca.components_])
    surf_basis_t, _ = np.linalg.qr(stacked_basis.T)
    surf_basis = surf_basis_t.T[:taste_dim]

    w_init = np.zeros((taste_dim, struct_dim + surf_dim), dtype=np.float32)
    w_init[:, struct_dim:] = surf_basis.astype(np.float32)
    return w_init


def _train_pluralistic_ensemble(
    phase2a_tensors: dict[str, object],
    webdev_tensors: dict[str, object],
    taste_tensors: dict[str, object],
    num_evaluators: int,
    w_init: np.ndarray,
    device: torch.device,
    *,
    anchor_weight: float,
    cb_weight: float,
    lam_taste: float,
    lam_webdev: float,
    taste_lr: float = 5e-4,
    struct_leak_weight: float = 1.0,
    reg_delta: float = 0.05,
    use_pluralistic: bool = True,
    epochs: int = 180,
    craft_lr: float = 2e-3,
    var_floor: float = 0.14,
    spread_weight: float = 0.25,
    cov_weight: float = 0.10,
    reg_shared: float = 0.01,
    temperature: float = 2.5,
    taste_batch_size: int = 512,
    seed: int = SEED,
) -> tuple[PlanishUIEnsemble, dict[str, object]]:
    """Train K=5 ensemble members coherently anchored to train-only `phi_surf` subspace `w_init`."""
    struct_dim = int(phase2a_tensors["phi_struct"].shape[1])
    surf_dim = int(phase2a_tensors["phi_surf"].shape[1])
    w_init_tensor = torch.tensor(w_init, dtype=torch.float32, device=device)

    ensemble = PlanishUIEnsemble(
        struct_dim=struct_dim,
        surf_dim=surf_dim,
        n_members=NUM_MEMBERS,
        hidden_dim=HIDDEN_DIM,
        taste_dim=TASTE_DIM,
        dropout=0.15,
    ).to(device)
    craft_slop_params: list[nn.Parameter] = []
    taste_params: list[nn.Parameter] = []
    for member_index in range(NUM_MEMBERS):
        torch.manual_seed(seed + member_index)
        head = ensemble.members[member_index]
        for layer in head.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        with torch.no_grad():
            small_noise = torch.randn_like(w_init_tensor) * 0.005
            head.taste_proj.weight.copy_(w_init_tensor + small_noise)
            head.taste_refine[3].weight.mul_(0.05)
            head.taste_refine[3].bias.zero_()
        craft_slop_params.extend(head.craft_proj.parameters())
        craft_slop_params.extend(head.craft_head.parameters())
        craft_slop_params.extend(head.slop_head.parameters())
        taste_params.extend(head.taste_proj.parameters())
        taste_params.extend(head.taste_refine.parameters())

    torch.manual_seed(seed)
    shared_pref_vec = nn.Parameter(torch.randn(TASTE_DIM, device=device) * 0.05)
    delta_pref_raw = nn.Parameter(torch.randn(num_evaluators, TASTE_DIM, device=device) * 0.05)
    web_pref_vec = nn.Parameter(torch.randn(TASTE_DIM, device=device) * 0.05)

    taste_params.extend([shared_pref_vec, web_pref_vec])
    if use_pluralistic:
        taste_params.append(delta_pref_raw)

    optimizer = torch.optim.AdamW(
        [
            {"params": craft_slop_params, "lr": craft_lr, "weight_decay": 1e-2},
            {"params": taste_params, "lr": taste_lr, "weight_decay": 2e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    p2a_struct = phase2a_tensors["phi_struct"]
    p2a_surf = phase2a_tensors["phi_surf"]
    p2a_v_det = phase2a_tensors["v_det"]
    p2a_slop = phase2a_tensors["slop_labels"]
    p2a_train_idx_np = phase2a_tensors["train_idx_np"]
    slop_train_idx = phase2a_tensors["slop_train_idx"]
    cb_src = phase2a_tensors["cb_src"]
    cb_dst = phase2a_tensors["cb_dst"]
    ss_src = phase2a_tensors["ss_src"]
    ss_dst = phase2a_tensors["ss_dst"]

    # Deterministic 92% bootstrap subset per member for strong Craft AUROC + calibrated uncertainty.
    member_craft_subsets: list[torch.Tensor] = []
    subset_size = max(1, int(round(0.92 * len(p2a_train_idx_np))))
    for member_index in range(NUM_MEMBERS):
        rng_member = np.random.default_rng(seed + member_index)
        picked = rng_member.choice(p2a_train_idx_np, size=subset_size, replace=False)
        member_craft_subsets.append(torch.tensor(picked, dtype=torch.long, device=device))

    wd_struct = webdev_tensors["phi_struct"]
    wd_surf = webdev_tensors["phi_surf"]
    wd_win_idx = webdev_tensors["win_idx"]
    wd_lose_idx = webdev_tensors["lose_idx"]

    ts_struct = taste_tensors["phi_struct"]
    ts_surf = taste_tensors["phi_surf"]
    ts_win_all = taste_tensors["win_idx"]
    ts_lose_all = taste_tensors["lose_idx"]
    ts_eval_all = taste_tensors["eval_idx"]
    taste_count = int(len(ts_win_all))
    batch_gen = np.random.default_rng(seed)

    last_ts_loss = 0.0
    last_wd_loss = 0.0
    for _ in range(epochs):
        ensemble.train()
        optimizer.zero_grad()

        delta_centered = delta_pref_raw - delta_pref_raw.mean(dim=0, keepdim=True)
        if use_pluralistic:
            evaluator_weights = shared_pref_vec.unsqueeze(0) + delta_centered
        else:
            evaluator_weights = shared_pref_vec.unsqueeze(0).expand(num_evaluators, TASTE_DIM)

        total_loss = shared_pref_vec.new_tensor(0.0)
        ts_loss_acc = 0.0
        wd_loss_acc = 0.0

        for member_index in range(NUM_MEMBERS):
            head = ensemble.members[member_index]
            craft_subset = member_craft_subsets[member_index]

            craft_pred, taste_pred, _, _ = head(p2a_struct[craft_subset], p2a_surf[craft_subset])
            craft_loss = functional.binary_cross_entropy(
                torch.clamp(craft_pred, 1e-5, 1.0 - 1e-5),
                p2a_v_det[craft_subset],
            )

            _, _, slop_pred, _ = head(p2a_struct[slop_train_idx], p2a_surf[slop_train_idx])
            slop_loss = functional.binary_cross_entropy(
                torch.clamp(slop_pred, 1e-5, 1.0 - 1e-5),
                p2a_slop[slop_train_idx],
            )

            taste_std = torch.sqrt(torch.var(taste_pred, dim=0) + 1e-6)
            p2a_spread_loss = torch.mean(torch.relu(0.12 - taste_std))

            ss_c_src, ss_t_src, _, _ = head(p2a_struct[ss_src], p2a_surf[ss_src])
            ss_c_dst, ss_t_dst, _, _ = head(p2a_struct[ss_dst], p2a_surf[ss_dst])
            ss_sep = torch.mean(torch.relu(torch.sum(ss_t_src * ss_t_dst, dim=-1)) ** 2)
            ss_craft_inv = torch.mean((ss_c_src - ss_c_dst) ** 2)

            _, cb_t_src, _, _ = head(p2a_struct[cb_src], p2a_surf[cb_src])
            _, cb_t_dst, _, _ = head(p2a_struct[cb_dst], p2a_surf[cb_dst])
            cb_taste_inv = torch.mean(1.0 - torch.sum(cb_t_src * cb_t_dst, dim=-1))

            # Subspace anchor and structural isolation (mean per-row L2 squared).
            anchor_loss = torch.mean(torch.sum((head.taste_proj.weight - w_init_tensor) ** 2, dim=1))
            struct_leak_loss = torch.mean(torch.sum(head.taste_proj.weight[:, :struct_dim] ** 2, dim=1))

            wd_loss = craft_loss.new_tensor(0.0)
            if len(wd_win_idx) > 0 and lam_webdev > 0.0:
                _, wd_t_win, _, _ = head(wd_struct[wd_win_idx], wd_surf[wd_win_idx])
                _, wd_t_lose, _, _ = head(wd_struct[wd_lose_idx], wd_surf[wd_lose_idx])
                wd_logits = torch.sum((wd_t_win - wd_t_lose) * web_pref_vec.unsqueeze(0), dim=-1) * temperature
                wd_loss = functional.softplus(-wd_logits).mean()

            ts_loss = craft_loss.new_tensor(0.0)
            ts_spread_loss = craft_loss.new_tensor(0.0)
            ts_cov_loss = craft_loss.new_tensor(0.0)
            if taste_count > 0 and lam_taste > 0.0:
                pick_size = min(taste_batch_size, taste_count)
                picked_np = batch_gen.choice(taste_count, size=pick_size, replace=False)
                picked_t = torch.tensor(picked_np, dtype=torch.long, device=device)
                win_batch = ts_win_all[picked_t]
                lose_batch = ts_lose_all[picked_t]
                eval_batch = ts_eval_all[picked_t]

                _, ts_t_win, _, _ = head(ts_struct[win_batch], ts_surf[win_batch])
                _, ts_t_lose, _, _ = head(ts_struct[lose_batch], ts_surf[lose_batch])
                batch_weights = evaluator_weights[eval_batch]
                ts_logits = torch.sum((ts_t_win - ts_t_lose) * batch_weights, dim=-1) * temperature
                ts_loss = functional.softplus(-ts_logits).mean()

                ts_batch_emb = torch.cat([ts_t_win, ts_t_lose], dim=0)
                ts_std = torch.sqrt(torch.var(ts_batch_emb, dim=0) + 1e-6)
                ts_spread_loss = torch.mean(torch.relu(var_floor - ts_std))

                centered = ts_batch_emb - ts_batch_emb.mean(dim=0, keepdim=True)
                cov = (centered.T @ centered) / float(max(1, centered.shape[0] - 1))
                off_diag = cov - torch.diag(torch.diag(cov))
                ts_cov_loss = torch.mean(off_diag ** 2)

            member_loss = (
                craft_loss
                + 0.6 * slop_loss
                + 0.3 * p2a_spread_loss
                + 1.5 * ss_sep
                + 2.0 * ss_craft_inv
                + cb_weight * cb_taste_inv
                + anchor_weight * anchor_loss
                + struct_leak_weight * struct_leak_loss
                + lam_webdev * wd_loss
                + lam_taste * ts_loss
                + spread_weight * ts_spread_loss
                + cov_weight * ts_cov_loss
            )
            total_loss = total_loss + member_loss / float(NUM_MEMBERS)
            ts_loss_acc += float(ts_loss.item()) / float(NUM_MEMBERS)
            wd_loss_acc += float(wd_loss.item()) / float(NUM_MEMBERS)

        pref_reg = (
            reg_shared * shared_pref_vec.pow(2).mean()
            + 0.01 * web_pref_vec.pow(2).mean()
            + (reg_delta * delta_centered.pow(2).mean() if use_pluralistic else 0.0)
        )
        total_loss = total_loss + pref_reg
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        last_ts_loss = ts_loss_acc
        last_wd_loss = wd_loss_acc

    ensemble.eval()
    with torch.no_grad():
        delta_final = (delta_pref_raw - delta_pref_raw.mean(dim=0, keepdim=True)).detach().cpu().numpy()
        shared_final = shared_pref_vec.detach().cpu().numpy()
        delta_norms = np.linalg.norm(delta_final, axis=1)
        drift_rows = [
            float(torch.mean(torch.sum((member.taste_proj.weight - w_init_tensor) ** 2, dim=1)).item())
            for member in ensemble.members
        ]
        struct_norms = [
            float(torch.mean(torch.sum(member.taste_proj.weight[:, :struct_dim] ** 2, dim=1)).item())
            for member in ensemble.members
        ]
        stats = {
            "shared_pref_norm": float(np.linalg.norm(shared_final)),
            "delta_pref_norm_mean": float(np.mean(delta_norms)) if use_pluralistic else 0.0,
            "delta_pref_norm_max": float(np.max(delta_norms)) if use_pluralistic else 0.0,
            "mean_anchor_row_drift": float(np.mean(drift_rows)),
            "mean_struct_block_norm2": float(np.mean(struct_norms)),
            "final_taste_bt_loss": last_ts_loss,
            "final_webdev_bt_loss": last_wd_loss,
        }
    return ensemble, stats


def _fit_bt_vector(deltas: np.ndarray, reg_c: float) -> np.ndarray:
    x_sym = np.vstack([deltas, -deltas])
    y_sym = np.concatenate([np.ones(len(deltas), dtype=np.int64), np.zeros(len(deltas), dtype=np.int64)])
    clf = LogisticRegression(fit_intercept=False, C=reg_c, max_iter=500, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn C keyword
    clf.fit(x_sym, y_sym)
    vec = clf.coef_[0].astype(np.float64)
    return vec / (np.linalg.norm(vec) + 1e-8)


def _eval_taste_dual_probes(
    embeddings: np.ndarray,
    pairs: list[tuple[int, int, str, str, str]],
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    is_contested: np.ndarray,
    label: str,
    *,
    verbose: bool = True,
) -> dict[str, object]:
    """Evaluate consensus vs per-designer using BOTH Evaluator A (proto) and Evaluator B (regularized BT)."""
    deltas_train = np.vstack([embeddings[pairs[pos][0]] - embeddings[pairs[pos][1]] for pos in train_idx])
    w_cons = _fit_bt_vector(deltas_train, reg_c=2.0)

    # Group train deltas by evaluator_id.
    eval_deltas_map: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for train_pos, pair_idx in enumerate(train_idx):
        eval_id = pairs[pair_idx][2]
        eval_deltas_map[eval_id].append(deltas_train[train_pos])

    proto_vectors: dict[str, np.ndarray] = {}
    bt_vectors: dict[str, np.ndarray] = {}
    for eval_id, vec_list in eval_deltas_map.items():
        stacked = np.vstack(vec_list)
        mean_delta = stacked.sum(axis=0).astype(np.float64)
        proto_vectors[eval_id] = mean_delta / (np.linalg.norm(mean_delta) + 1e-8)
        bt_vectors[eval_id] = _fit_bt_vector(stacked, reg_c=1.0)

    cons_correct = np.zeros(len(eval_idx), dtype=bool)
    proto_correct = np.zeros(len(eval_idx), dtype=bool)
    bt_correct = np.zeros(len(eval_idx), dtype=bool)
    eval_ids_list: list[str] = []

    for out_pos, pair_idx in enumerate(eval_idx):
        win_idx, lose_idx, eval_id, _, _ = pairs[pair_idx]
        eval_ids_list.append(eval_id)
        delta = (embeddings[win_idx] - embeddings[lose_idx]).astype(np.float64)
        cons_correct[out_pos] = float(np.dot(w_cons, delta)) > 0.0

        proto_vec = proto_vectors.get(eval_id, np.zeros_like(w_cons))
        proto_correct[out_pos] = float(np.dot(0.65 * w_cons + 0.35 * proto_vec, delta)) > 0.0

        bt_vec = bt_vectors.get(eval_id, w_cons)
        blended = 0.5 * w_cons + 0.5 * bt_vec
        blended = blended / (np.linalg.norm(blended) + 1e-8)
        bt_correct[out_pos] = float(np.dot(blended, delta)) > 0.0

    contested_mask = is_contested[eval_idx]
    per_eval_bt_acc: dict[str, float] = {}
    for eval_id in sorted(set(eval_ids_list)):
        mask = np.array([item == eval_id for item in eval_ids_list], dtype=bool)
        per_eval_bt_acc[eval_id] = float(np.mean(bt_correct[mask]))

    if verbose:
        print(
            f"  [{label}] cons={float(np.mean(cons_correct)):.4f} "
            f"(contested={float(np.mean(cons_correct[contested_mask])):.4f}) | "
            f"proto={float(np.mean(proto_correct)):.4f} "
            f"(contested={float(np.mean(proto_correct[contested_mask])):.4f}) | "
            f"bt_probe={float(np.mean(bt_correct)):.4f} "
            f"(contested={float(np.mean(bt_correct[contested_mask])):.4f})"
        )

    return {
        "consensus_acc": float(np.mean(cons_correct)),
        "consensus_contested_acc": float(np.mean(cons_correct[contested_mask])) if np.any(contested_mask) else None,
        "proto_per_designer_acc": float(np.mean(proto_correct)),
        "proto_per_designer_contested_acc": float(np.mean(proto_correct[contested_mask])) if np.any(contested_mask) else None,
        "bt_probe_per_designer_acc": float(np.mean(bt_correct)),
        "bt_probe_per_designer_contested_acc": float(np.mean(bt_correct[contested_mask])) if np.any(contested_mask) else None,
        "mcnemar_proto_vs_cons": _mcnemar_exact(proto_correct, cons_correct),
        "mcnemar_contested_proto_vs_cons": (
            _mcnemar_exact(proto_correct[contested_mask], cons_correct[contested_mask])
            if np.any(contested_mask)
            else None
        ),
        "mcnemar_bt_vs_cons": _mcnemar_exact(bt_correct, cons_correct),
        "mcnemar_contested_bt_vs_cons": (
            _mcnemar_exact(bt_correct[contested_mask], cons_correct[contested_mask])
            if np.any(contested_mask)
            else None
        ),
        "per_evaluator_bt_probe_acc": per_eval_bt_acc,
        "_cons_correct": cons_correct,
        "_proto_correct": proto_correct,
        "_bt_correct": bt_correct,
        "_contested_mask": contested_mask,
    }


def _build_taste_tensors(taste: dict[str, object], train_indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    pairs = taste["pairs"]
    eval_idx_arr = taste["evaluator_indices"]
    return {
        "phi_struct": torch.tensor(taste["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(taste["phi_surf"], dtype=torch.float32, device=device),
        "win_idx": torch.tensor([pairs[pos][0] for pos in train_indices], dtype=torch.long, device=device),
        "lose_idx": torch.tensor([pairs[pos][1] for pos in train_indices], dtype=torch.long, device=device),
        "eval_idx": torch.tensor(eval_idx_arr[train_indices], dtype=torch.long, device=device),
    }


def _build_webdev_tensors(webdev: dict[str, object], train_indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    winners = webdev["winners"]
    win_indices = [2 * int(pos) if winners[pos] == 1 else (2 * int(pos) + 1) for pos in train_indices]
    lose_indices = [(2 * int(pos) + 1) if winners[pos] == 1 else 2 * int(pos) for pos in train_indices]
    return {
        "phi_struct": torch.tensor(webdev["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(webdev["phi_surf"], dtype=torch.float32, device=device),
        "win_idx": torch.tensor(win_indices, dtype=torch.long, device=device),
        "lose_idx": torch.tensor(lose_indices, dtype=torch.long, device=device),
    }


def _eval_webdev_bt(
    feats_all: np.ndarray,
    winners: np.ndarray,
    craft_matched: np.ndarray,
    train_pairs: np.ndarray,
    eval_pairs: np.ndarray,
    *,
    reg_c: float = 1.5,
) -> tuple[dict[str, object], np.ndarray]:
    deltas_tr = np.vstack([feats_all[2 * int(pos)] - feats_all[2 * int(pos) + 1] for pos in train_pairs])
    y_tr = winners[train_pairs]
    # Mirror pairs so zero-intercept LogisticRegression learns clean anti-symmetric BT weights.
    x_sym = np.vstack([deltas_tr, -deltas_tr])
    y_sym = np.concatenate([y_tr, 1 - y_tr])
    clf = LogisticRegression(fit_intercept=False, C=reg_c, max_iter=500, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn C keyword
    clf.fit(x_sym, y_sym)

    deltas_ev = np.vstack([feats_all[2 * int(pos)] - feats_all[2 * int(pos) + 1] for pos in eval_pairs])
    preds = clf.predict(deltas_ev)
    correct = preds == winners[eval_pairs]
    cm_mask = craft_matched[eval_pairs]
    return {
        "acc_all": float(np.mean(correct)),
        "acc_craft_matched": float(np.mean(correct[cm_mask])) if np.any(cm_mask) else None,
        "n_eval": int(len(eval_pairs)),
        "n_craft_matched": int(np.sum(cm_mask)),
    }, correct


def _encode_ensemble_features(
    ensemble: PlanishUIEnsemble,
    phi_struct_t: torch.Tensor,
    phi_surf_t: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with torch.no_grad():
        craft_out, _, taste_out, slop_out = ensemble.predict(phi_struct_t, phi_surf_t)
    return craft_out.cpu().numpy(), taste_out.cpu().numpy(), slop_out.cpu().numpy()


def _strip_private(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if not key.startswith("_")}


def _compare_pair(model_a: dict[str, object], model_b: dict[str, object], probe_key: str) -> dict[str, object]:
    correct_a = model_a[probe_key]
    correct_b = model_b[probe_key]
    contested = model_a["_contested_mask"]
    return {
        "overall": _mcnemar_exact(correct_a, correct_b),
        "contested": _mcnemar_exact(correct_a[contested], correct_b[contested]) if np.any(contested) else None,
    }


def _embedding_geometry_stats(embeddings: np.ndarray) -> dict[str, float]:
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    total = float(np.sum(eigvals))
    if total <= 1e-12:
        return {"effective_rank": 0.0, "dim_std_min": 0.0, "dim_std_mean": 0.0}
    probs = eigvals / total
    probs = probs[probs > 1e-12]
    eff_rank = float(np.exp(-np.sum(probs * np.log(probs))))
    dim_stds = np.std(embeddings, axis=0)
    return {
        "effective_rank": eff_rank,
        "dim_std_min": float(np.min(dim_stds)),
        "dim_std_mean": float(np.mean(dim_stds)),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    phase2a = _load_phase2a_state()
    webdev = _load_webdev_data(device)
    taste = _load_taste_data(device)

    baseline_ens, _ = load_ensemble_safetensors(ACTIVE_CKPT, device=str(device))
    baseline_ens.eval()
    p2a_baseline_val = _evaluate_phase2a_metrics(baseline_ens, phase2a, device, split="val")
    p2a_baseline_test = _evaluate_phase2a_metrics(baseline_ens, phase2a, device, split="test")
    val_min_craft_auroc = min(0.95, float(p2a_baseline_val["craft_auroc_ge_075"]) - 0.015)
    print("Phase 2A v2 active baseline (val):", json.dumps(_strip_private(p2a_baseline_val), indent=2))
    print("Phase 2A v2 active baseline (test):", json.dumps(_strip_private(p2a_baseline_test), indent=2))
    print(f"Val guardrail min_craft_auroc={val_min_craft_auroc:.4f} (relative to active baseline val)")

    # Build Phase 2A CUDA tensors.
    p2a_tensors = {
        "phi_struct": torch.tensor(phase2a["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(phase2a["phi_surf"], dtype=torch.float32, device=device),
        "v_det": torch.tensor(phase2a["v_det"], dtype=torch.float32, device=device),
        "slop_labels": torch.tensor(phase2a["slop_labels"], dtype=torch.float32, device=device),
        "train_idx_np": phase2a["train_idx"],
        "slop_train_idx": torch.tensor(phase2a["slop_train_idx"], dtype=torch.long, device=device),
        "cb_src": torch.tensor([pair[0] for pair in phase2a["craft_break_train"]], dtype=torch.long, device=device),
        "cb_dst": torch.tensor([pair[1] for pair in phase2a["craft_break_train"]], dtype=torch.long, device=device),
        "ss_src": torch.tensor([pair[0] for pair in phase2a["style_shift_train"]], dtype=torch.long, device=device),
        "ss_dst": torch.tensor([pair[1] for pair in phase2a["style_shift_train"]], dtype=torch.long, device=device),
    }

    # Audit legacy Phase 2B prompt_id split with raw_siglip.
    print("\n--- Legacy prompt_id Split Audit (raw_siglip) ---")
    legacy_siglip = _eval_taste_dual_probes(
        taste["siglip_rgb"],
        taste["pairs"],
        taste["legacy_train_idx"],
        taste["legacy_test_idx"],
        taste["is_contested"],
        "raw_siglip_legacy_prompt_split",
    )

    # Validation sweep (strictly on val / inner_val, never touching test splits).
    struct_dim = int(phase2a["phi_struct"].shape[1])
    w_init_inner = _build_surf_subspace_init(
        taste["phi_surf"],
        taste["pairs"],
        taste["inner_train_idx"],
        webdev["phi_surf"],
        webdev["winners"],
        webdev["inner_train_pairs"],
        struct_dim=struct_dim,
        taste_dim=TASTE_DIM,
        use_pluralistic=True,
        ridge_c=0.005,
    )
    sweep_configs = [
        {"name": "a0.5_cb2.5_t0.25_w0.15_lr5e4", "anchor_weight": 0.5, "cb_weight": 2.5, "lam_taste": 0.25, "lam_webdev": 0.15, "taste_lr": 5e-4, "struct_leak_weight": 1.0},
        {"name": "a1.0_cb2.5_t0.25_w0.15_lr5e4", "anchor_weight": 1.0, "cb_weight": 2.5, "lam_taste": 0.25, "lam_webdev": 0.15, "taste_lr": 5e-4, "struct_leak_weight": 1.0},
        {"name": "a0.5_cb3.5_t0.25_w0.15_lr5e4", "anchor_weight": 0.5, "cb_weight": 3.5, "lam_taste": 0.25, "lam_webdev": 0.15, "taste_lr": 5e-4, "struct_leak_weight": 1.0},
        {"name": "a1.0_cb3.5_t0.40_w0.20_lr5e4", "anchor_weight": 1.0, "cb_weight": 3.5, "lam_taste": 0.40, "lam_webdev": 0.20, "taste_lr": 5e-4, "struct_leak_weight": 1.0},
        {"name": "a2.0_cb3.5_t0.25_w0.15_lr3e4", "anchor_weight": 2.0, "cb_weight": 3.5, "lam_taste": 0.25, "lam_webdev": 0.15, "taste_lr": 3e-4, "struct_leak_weight": 1.5},
        {"name": "a0.25_cb3.5_t0.40_w0.25_lr5e4", "anchor_weight": 0.25, "cb_weight": 3.5, "lam_taste": 0.40, "lam_webdev": 0.25, "taste_lr": 5e-4, "struct_leak_weight": 1.0},
    ]

    wd_inner_tensors = _build_webdev_tensors(webdev, webdev["inner_train_pairs"], device)
    ts_inner_tensors = _build_taste_tensors(taste, taste["inner_train_idx"], device)
    num_evaluators = len(taste["evaluator_ids"])

    print("\n--- Validation Sweep (6 configs, surf-anchored, strict inner_val splits) ---")
    sweep_results: list[dict[str, object]] = []
    best_entry: dict[str, object] | None = None
    best_score = -1.0

    for config in sweep_configs:
        sweep_ens, train_stats = _train_pluralistic_ensemble(
            p2a_tensors,
            wd_inner_tensors,
            ts_inner_tensors,
            num_evaluators,
            w_init_inner,
            device,
            anchor_weight=float(config["anchor_weight"]),
            cb_weight=float(config["cb_weight"]),
            lam_taste=float(config["lam_taste"]),
            lam_webdev=float(config["lam_webdev"]),
            taste_lr=float(config["taste_lr"]),
            struct_leak_weight=float(config["struct_leak_weight"]),
            use_pluralistic=True,
            epochs=180,
        )
        p2a_val = _evaluate_phase2a_metrics(sweep_ens, phase2a, device, split="val")
        guards_ok = _passes_p2a_guardrails(p2a_val, check_uncertainty=False, min_craft_auroc=val_min_craft_auroc)

        wd_c_np, wd_taste_np, wd_s_np = _encode_ensemble_features(
            sweep_ens,
            wd_inner_tensors["phi_struct"],
            wd_inner_tensors["phi_surf"],
        )
        wd_feats = np.hstack([wd_taste_np, wd_c_np[:, None], wd_s_np[:, None]])
        wd_val_res, _ = _eval_webdev_bt(
            wd_feats,
            webdev["winners"],
            webdev["craft_matched"],
            webdev["inner_train_pairs"],
            webdev["inner_val_pairs"],
        )

        _, ts_taste_np, _ = _encode_ensemble_features(sweep_ens, ts_inner_tensors["phi_struct"], ts_inner_tensors["phi_surf"])
        ts_val_res = _eval_taste_dual_probes(
            ts_taste_np,
            taste["pairs"],
            taste["inner_train_idx"],
            taste["inner_val_idx"],
            taste["is_contested"],
            f"val:{config['name']}",
            verbose=False,
        )

        score = (
            float(ts_val_res["bt_probe_per_designer_contested_acc"] or 0.0)
            + 0.5 * float(ts_val_res["bt_probe_per_designer_acc"])
            + 0.5 * float(ts_val_res["proto_per_designer_acc"])
            + 0.5 * float(wd_val_res["acc_all"])
        )
        entry = {
            "config": config,
            "val_score": score,
            "val_guards_ok": guards_ok,
            "p2a_val": _strip_private(p2a_val),
            "webdev_val": wd_val_res,
            "taste_val": {
                "cons": ts_val_res["consensus_acc"],
                "proto": ts_val_res["proto_per_designer_acc"],
                "proto_contested": ts_val_res["proto_per_designer_contested_acc"],
                "bt_probe": ts_val_res["bt_probe_per_designer_acc"],
                "bt_probe_contested": ts_val_res["bt_probe_per_designer_contested_acc"],
            },
            "train_stats": train_stats,
        }
        sweep_results.append(entry)
        print(
            f"  {config['name']}: guards={guards_ok} "
            f"(auroc={p2a_val['craft_auroc_ge_075']:.3f} dis={p2a_val['disentanglement_ratio']:.2f} "
            f"slop={p2a_val['slop_auroc_within_aes']:.3f} ss_c={p2a_val['ss_craft_diff']:.3f}) | "
            f"wd_val={wd_val_res['acc_all']:.3f} | "
            f"taste_val_bt={ts_val_res['bt_probe_per_designer_acc']:.4f} "
            f"(cont={ts_val_res['bt_probe_per_designer_contested_acc']:.4f}) | "
            f"proto={ts_val_res['proto_per_designer_acc']:.4f} | "
            f"score={score:.4f}"
        )
        if guards_ok and score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None:
        print("WARNING: No sweep config passed all Phase 2A val guardrails; picking highest val_score for diagnosis.")
        best_entry = max(sweep_results, key=lambda item: float(item["val_score"]))

    best_cfg = best_entry["config"]
    print(f"\nSelected config from val sweep: {best_cfg['name']} (val_guards_ok={best_entry['val_guards_ok']})")

    # Retrain winning pluralistic config ONCE on full train splits (0% test overlap).
    wd_full_tensors = _build_webdev_tensors(webdev, webdev["train_pairs"], device)
    ts_full_tensors = _build_taste_tensors(taste, taste["train_idx"], device)
    w_init_plural_full = _build_surf_subspace_init(
        taste["phi_surf"],
        taste["pairs"],
        taste["train_idx"],
        webdev["phi_surf"],
        webdev["winners"],
        webdev["train_pairs"],
        struct_dim=struct_dim,
        taste_dim=TASTE_DIM,
        use_pluralistic=True,
        ridge_c=0.005,
    )
    w_init_single_full = _build_surf_subspace_init(
        taste["phi_surf"],
        taste["pairs"],
        taste["train_idx"],
        webdev["phi_surf"],
        webdev["winners"],
        webdev["train_pairs"],
        struct_dim=struct_dim,
        taste_dim=TASTE_DIM,
        use_pluralistic=False,
        ridge_c=0.005,
    )

    print("\n--- Training Final Pluralistic Model (full train splits) ---")
    plural_ens, plural_stats = _train_pluralistic_ensemble(
        p2a_tensors,
        wd_full_tensors,
        ts_full_tensors,
        num_evaluators,
        w_init_plural_full,
        device,
        anchor_weight=float(best_cfg["anchor_weight"]),
        cb_weight=float(best_cfg["cb_weight"]),
        lam_taste=float(best_cfg["lam_taste"]),
        lam_webdev=float(best_cfg["lam_webdev"]),
        taste_lr=float(best_cfg["taste_lr"]),
        struct_leak_weight=float(best_cfg["struct_leak_weight"]),
        use_pluralistic=True,
        epochs=180,
    )
    p2a_plural_test = _evaluate_phase2a_metrics(plural_ens, phase2a, device, split="test")
    print("Phase 2C.2 pluralistic P2A test:", json.dumps(_strip_private(p2a_plural_test), indent=2))

    # Apples-to-apples single-vector ablation on identical winning hyperparameters.
    print("\n--- Training Single-Vector Ablation (use_pluralistic=False) ---")
    single_ens, single_stats = _train_pluralistic_ensemble(
        p2a_tensors,
        wd_full_tensors,
        ts_full_tensors,
        num_evaluators,
        w_init_single_full,
        device,
        anchor_weight=float(best_cfg["anchor_weight"]),
        cb_weight=float(best_cfg["cb_weight"]),
        lam_taste=float(best_cfg["lam_taste"]),
        lam_webdev=float(best_cfg["lam_webdev"]),
        taste_lr=float(best_cfg["taste_lr"]),
        struct_leak_weight=float(best_cfg["struct_leak_weight"]),
        use_pluralistic=False,
        epochs=180,
    )
    p2a_single_test = _evaluate_phase2a_metrics(single_ens, phase2a, device, split="test")

    # Scaled WebDev Arena held-out test evaluation.
    print("\n--- Scaled Arena-WebDev-Preferences Test Eval ---")
    wd_te = webdev["test_pairs"]
    wd_tr = webdev["train_pairs"]
    winners = webdev["winners"]
    cm_all = webdev["craft_matched"]
    cm_te = cm_all[wd_te]
    y_te = winners[wd_te]

    craft_scores_te = webdev["v_det_a"][wd_te] - webdev["v_det_b"][wd_te]
    craft_preds_te = np.where(craft_scores_te > 0.0, 1, np.where(craft_scores_te < 0.0, 0, -1))
    craft_correct_te = np.where(craft_preds_te == -1, False, craft_preds_te == y_te)
    craft_acc_all = float(np.mean(np.where(craft_preds_te == -1, 0.5, (craft_preds_te == y_te).astype(float))))
    craft_acc_cm = (
        float(np.mean(np.where(craft_preds_te[cm_te] == -1, 0.5, (craft_preds_te[cm_te] == y_te[cm_te]).astype(float))))
        if np.any(cm_te)
        else None
    )

    siglip_wd_res, siglip_wd_corr = _eval_webdev_bt(webdev["siglip_rgb"], winners, cm_all, wd_tr, wd_te, reg_c=2.0)

    def _eval_ens_webdev(ens: PlanishUIEnsemble) -> tuple[dict[str, object], np.ndarray, dict[str, object]]:
        c_np, t_np, s_np = _encode_ensemble_features(ens, wd_full_tensors["phi_struct"], wd_full_tensors["phi_surf"])
        combined_feats = np.hstack([t_np, c_np[:, None], s_np[:, None]])
        comb_res, comb_corr = _eval_webdev_bt(combined_feats, winners, cm_all, wd_tr, wd_te, reg_c=1.5)
        taste_only_res, _ = _eval_webdev_bt(t_np, winners, cm_all, wd_tr, wd_te, reg_c=1.5)
        return comb_res, comb_corr, taste_only_res

    p2a_wd_res, p2a_wd_corr, p2a_wd_taste_only = _eval_ens_webdev(baseline_ens)
    plural_wd_res, plural_wd_corr, plural_wd_taste_only = _eval_ens_webdev(plural_ens)
    single_wd_res, single_wd_corr, single_wd_taste_only = _eval_ens_webdev(single_ens)

    p2a_wd_res["mcnemar_vs_craft"] = _mcnemar_exact(p2a_wd_corr, craft_correct_te)
    p2a_wd_res["mcnemar_vs_siglip"] = _mcnemar_exact(p2a_wd_corr, siglip_wd_corr)
    plural_wd_res["mcnemar_vs_craft"] = _mcnemar_exact(plural_wd_corr, craft_correct_te)
    plural_wd_res["mcnemar_vs_siglip"] = _mcnemar_exact(plural_wd_corr, siglip_wd_corr)
    plural_wd_res["mcnemar_vs_p2a_frozen"] = _mcnemar_exact(plural_wd_corr, p2a_wd_corr)
    plural_wd_res["mcnemar_vs_single_vec"] = _mcnemar_exact(plural_wd_corr, single_wd_corr)
    print(
        f"  webdev test (n={len(wd_te)}, cm={int(np.sum(cm_te))}): "
        f"craft={craft_acc_all:.4f} | siglip={siglip_wd_res['acc_all']:.4f} | "
        f"p2a_frozen={p2a_wd_res['acc_all']:.4f} | single_vec={single_wd_res['acc_all']:.4f} | "
        f"pluralistic={plural_wd_res['acc_all']:.4f} "
        f"(taste_only={plural_wd_taste_only['acc_all']:.4f}, cm={plural_wd_res['acc_craft_matched']})"
    )

    # Strict image-disjoint TASTE test evaluation (0% image overlap).
    print("\n--- Strict Image-Disjoint TASTE Test Eval (0% image overlap) ---")
    _, base_taste_np, _ = _encode_ensemble_features(baseline_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])
    _, plural_taste_np, _ = _encode_ensemble_features(plural_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])
    _, single_taste_np, _ = _encode_ensemble_features(single_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])

    taste_siglip = _eval_taste_dual_probes(
        taste["siglip_rgb"], taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "raw_siglip_strict"
    )
    taste_p2a = _eval_taste_dual_probes(
        base_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "phase2a_v2_frozen_strict"
    )
    taste_single = _eval_taste_dual_probes(
        single_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "v03_single_vec_ablation_strict"
    )
    taste_plural = _eval_taste_dual_probes(
        plural_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "v03_pluralistic_strict"
    )

    plural_vs_siglip_proto = _compare_pair(taste_plural, taste_siglip, "_proto_correct")
    plural_vs_siglip_bt = _compare_pair(taste_plural, taste_siglip, "_bt_correct")
    plural_vs_single_proto = _compare_pair(taste_plural, taste_single, "_proto_correct")
    plural_vs_single_bt = _compare_pair(taste_plural, taste_single, "_bt_correct")

    # Save experimental checkpoint always; promote ONLY if honest gate passes.
    passes_guardrails = _passes_p2a_guardrails(p2a_plural_test, check_uncertainty=True)
    beats_siglip_proto = (
        float(taste_plural["proto_per_designer_acc"]) > float(taste_siglip["proto_per_designer_acc"])
        and float(taste_plural["proto_per_designer_contested_acc"] or 0.0)
        > float(taste_siglip["proto_per_designer_contested_acc"] or 0.0)
        and float(taste_plural["proto_per_designer_acc"]) > float(taste_plural["consensus_acc"])
    )
    beats_siglip_bt = (
        float(taste_plural["bt_probe_per_designer_acc"]) > float(taste_siglip["bt_probe_per_designer_acc"])
        and float(taste_plural["bt_probe_per_designer_contested_acc"] or 0.0)
        > float(taste_siglip["bt_probe_per_designer_contested_acc"] or 0.0)
        and float(taste_plural["bt_probe_per_designer_acc"]) > float(taste_plural["consensus_acc"])
    )
    beats_siglip_taste = bool(beats_siglip_proto and beats_siglip_bt)
    beats_craft_webdev = float(plural_wd_res["acc_all"]) > craft_acc_all
    promoted = bool(passes_guardrails and beats_siglip_taste and beats_craft_webdev)

    metadata = {
        "license": "Apache-2.0 / MIT / CC-BY-4.0 compatible",
        "training_data": (
            f"AesCode-358K (n=120) + cal (n=12) + DOM CF (CB=145, SS=150) + "
            f"arena-webdev-preferences ({webdev['n_pairs']} pairs) + "
            f"TASTE (10 pro designers, strict image-disjoint split)"
        ),
        "struct_backbone": DINO_MODEL,
        "surf_backbone": SIGLIP_MODEL,
        "phase": "2c2_surf_anchored_pluralistic_taste",
        "promoted_as_active": promoted,
        "selected_config": best_cfg["name"],
        "webdev_test_acc_all": plural_wd_res["acc_all"],
        "taste_strict_bt_probe_acc": taste_plural["bt_probe_per_designer_acc"],
        "taste_strict_proto_acc": taste_plural["proto_per_designer_acc"],
        "p2a_craft_auroc": p2a_plural_test["craft_auroc_ge_075"],
        "p2a_disentanglement_ratio": p2a_plural_test["disentanglement_ratio"],
    }
    save_ensemble_safetensors(plural_ens, EXP_CKPT, metadata=metadata)
    if promoted:
        save_ensemble_safetensors(plural_ens, ACTIVE_CKPT, metadata=metadata)

    output = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "promoted_as_active_checkpoint": promoted,
        "passes_p2a_guardrails": bool(passes_guardrails),
        "beats_siglip_taste_proto": bool(beats_siglip_proto),
        "beats_siglip_taste_bt_probe": bool(beats_siglip_bt),
        "beats_siglip_taste": beats_siglip_taste,
        "beats_craft_webdev": bool(beats_craft_webdev),
        "saved_exp_checkpoint": str(EXP_CKPT.relative_to(REPO_ROOT)),
        "selected_config": best_cfg,
        "pluralistic_train_stats": plural_stats,
        "single_vec_train_stats": single_stats,
        "embedding_geometry": {
            "phase2a_v2_frozen": _embedding_geometry_stats(base_taste_np),
            "v03_single_vec_ablation": _embedding_geometry_stats(single_taste_np),
            "v03_pluralistic": _embedding_geometry_stats(plural_taste_np),
        },
        "validation_sweep": sweep_results,
        "p2a_baseline_v2_val": _strip_private(p2a_baseline_val),
        "p2a_baseline_v2_test": _strip_private(p2a_baseline_test),
        "p2a_pluralistic_v03_test": _strip_private(p2a_plural_test),
        "p2a_single_vec_v03_test": _strip_private(p2a_single_test),
        "webdev_arena_scaled": {
            "total_pairs": int(webdev["n_pairs"]),
            "train_pairs": int(len(wd_tr)),
            "test_pairs": int(len(wd_te)),
            "test_craft_matched_pairs": int(np.sum(cm_te)),
            "craft_only_vdet": {"acc_all": craft_acc_all, "acc_craft_matched": craft_acc_cm},
            "raw_siglip_bt": siglip_wd_res,
            "phase2a_v2_frozen_bt": p2a_wd_res,
            "phase2a_v2_frozen_taste_only": p2a_wd_taste_only,
            "v03_single_vec_bt": single_wd_res,
            "v03_single_vec_taste_only": single_wd_taste_only,
            "v03_pluralistic_bt": plural_wd_res,
            "v03_pluralistic_taste_only": plural_wd_taste_only,
        },
        "taste_leakage_audit": {
            **taste["leakage_audit"],
            "n_images": int(taste["n_images"]),
            "n_components": int(taste["n_components"]),
            "component_size_dist": taste["component_size_dist"],
            "raw_siglip_legacy_prompt_split": _strip_private(legacy_siglip),
        },
        "taste_strict_image_disjoint": {
            "total_pairs": int(len(taste["pairs"])),
            "train_pairs": int(len(taste["train_idx"])),
            "test_pairs": int(len(taste["test_idx"])),
            "test_contested_pairs": int(np.sum(taste["is_contested"][taste["test_idx"]])),
            "raw_siglip": _strip_private(taste_siglip),
            "phase2a_v2_frozen": _strip_private(taste_p2a),
            "v03_single_vec_ablation": _strip_private(taste_single),
            "v03_pluralistic": _strip_private(taste_plural),
            "mcnemar_plural_vs_siglip_proto": plural_vs_siglip_proto,
            "mcnemar_plural_vs_siglip_bt_probe": plural_vs_siglip_bt,
            "mcnemar_plural_vs_single_proto": plural_vs_single_proto,
            "mcnemar_plural_vs_single_bt_probe": plural_vs_single_bt,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Phase 2C Summary ===")
    print(
        f"Promoted={promoted} | P2A_guards={passes_guardrails} | "
        f"beats_siglip_proto={beats_siglip_proto} | beats_siglip_bt={beats_siglip_bt} | "
        f"beats_craft_webdev={beats_craft_webdev}"
    )
    print(f"Saved {OUT_PATH} and {EXP_CKPT}")


if __name__ == "__main__":
    main()
