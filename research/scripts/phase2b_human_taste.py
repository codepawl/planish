"""Phase 2B: Real human web preference (`arena-webdev-preferences`) & pro designer taste (`TASTE`).

Jointly trains and evaluates a K=5 `PlanishUIEnsemble` on:
1. Phase 2A v2 Craft + Slop + direct counterfactuals (untouched regression split CB=33, SS=34).
2. `lmarena-ai/arena-webdev-preferences` (CC-BY-4.0) real human A/B web pairs (70/30 grouped by session_id).
3. `purvanshi/TASTE` (MIT) 10 pro designer rankings across unseen prompts (70/30 grouped by prompt_id).

Keeps `PlanishUIHead` / `PlanishUIEnsemble` safetensors format 100% backward-compatible.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from PIL import Image
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoImageProcessor, AutoModel

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.model import (
    PlanishUIEnsemble,
    PlanishUIHead,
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
EXP_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_phase2b_exp.safetensors"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase2b_human_taste.json"

DINO_MODEL = "facebook/dinov2-small"
SIGLIP_MODEL = "google/siglip-base-patch16-224"
SEED = 42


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
    """Reconstruct exact Phase 2A v2 ordering, splits, and cached dual embeddings."""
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
            cb_id = f"p2_cb{kind}_{parent_id}"
            items.append(
                {
                    "id": cb_id,
                    "group": "cf_craft_break",
                    "parent_id": parent_id,
                    "path": cf_html_dir / f"{cb_id}.html",
                    "proof_dir": cf_proofs_dir / cb_id,
                    "cliche": _cliche_label(cf_html_dir / f"{cb_id}.html"),
                }
            )
            cf_specs.append(("craft_break", parent_id, cb_id))
        for shift_index in (0, 1):
            ss_id = f"p2_ss{shift_index}_{parent_id}"
            items.append(
                {
                    "id": ss_id,
                    "group": "cf_style_shift",
                    "parent_id": parent_id,
                    "path": cf_html_dir / f"{ss_id}.html",
                    "proof_dir": cf_proofs_dir / ss_id,
                    "cliche": _cliche_label(cf_html_dir / f"{ss_id}.html"),
                }
            )
            cf_specs.append(("style_shift", parent_id, ss_id))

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
    kept_records = [kept_records[int(i)] for i in order]
    dom_matrix = np.vstack([dom_stats[int(i)] for i in order])
    palette_matrix = np.vstack([palettes[int(i)] for i in order])

    cached = np.load(P2A_EMBS)
    dino_wire = cached["dino_wire"]
    siglip_rgb = cached["siglip_rgb"]
    if len(dino_wire) != len(kept_records):
        raise RuntimeError(f"Phase 2A cache mismatch: {len(dino_wire)} vs {len(kept_records)}")

    id_to_index = {str(record["id"]): i for i, record in enumerate(kept_records)}
    v_det = np.array([float(record["v_det"]) for record in kept_records], dtype=np.float32)
    groups = np.array([str(record["group"]) for record in kept_records])
    parent_ids = np.array([str(record["parent_id"]) for record in kept_records])
    slop_labels = np.array([float(record["cliche"]) for record in kept_records], dtype=np.float32)

    valid_cb: list[tuple[int, int]] = []
    valid_ss: list[tuple[int, int]] = []
    for kind, parent_id, clone_id in cf_specs:
        if parent_id not in id_to_index or clone_id not in id_to_index:
            continue
        src, dst = id_to_index[parent_id], id_to_index[clone_id]
        if kind == "craft_break" and (v_det[src] - v_det[dst]) >= 0.15:
            valid_cb.append((src, dst))
        elif kind == "style_shift" and abs(v_det[src] - v_det[dst]) <= 0.15:
            valid_ss.append((src, dst))

    phi_struct = _unit_concat(dino_wire, dom_matrix, weight=0.75)
    phi_surf = _unit_concat(siglip_rgb, palette_matrix, weight=0.35)

    outer = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    train_idx, temp_idx = next(outer.split(phi_struct, v_det, groups=parent_ids))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(inner.split(phi_struct[temp_idx], v_det[temp_idx], groups=parent_ids[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    slop_train_idx = train_idx[np.isin(groups[train_idx], ["aescode_website", "aescode_component", "calibration_clean"])]
    cb_train = [(a, b) for a, b in valid_cb if a in train_set and b in train_set]
    ss_train = [(a, b) for a, b in valid_ss if a in train_set and b in train_set]
    cb_test = [(a, b) for a, b in valid_cb if a in test_set and b in test_set]
    ss_test = [(a, b) for a, b in valid_ss if a in test_set and b in test_set]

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
        "cb_train": cb_train,
        "ss_train": ss_train,
        "cb_test": cb_test,
        "ss_test": ss_test,
    }


def _evaluate_phase2a_metrics(
    ensemble: PlanishUIEnsemble,
    p2a: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    phi_struct_t = torch.tensor(p2a["phi_struct"], dtype=torch.float32, device=device)
    phi_surf_t = torch.tensor(p2a["phi_surf"], dtype=torch.float32, device=device)
    with torch.no_grad():
        craft_mean, craft_std, taste_mean, slop_mean = ensemble.predict(phi_struct_t, phi_surf_t)
    craft_np = craft_mean.cpu().numpy()
    std_np = craft_std.cpu().numpy()
    taste_np = taste_mean.cpu().numpy()
    slop_np = slop_mean.cpu().numpy()

    v_det = p2a["v_det"]
    slop_labels = p2a["slop_labels"]
    groups = p2a["groups"]
    test_idx = p2a["test_idx"]
    cb_test = p2a["cb_test"]
    ss_test = p2a["ss_test"]

    craft_mae = float(np.mean(np.abs(craft_np[test_idx] - v_det[test_idx])))
    binary_pass = (v_det[test_idx] >= 0.75).astype(int)
    craft_auroc = float(roc_auc_score(binary_pass, craft_np[test_idx]))

    cb_taste_dists = [1.0 - float(np.dot(taste_np[a], taste_np[b])) for a, b in cb_test]
    ss_craft_diffs = [abs(float(craft_np[a] - craft_np[b])) for a, b in ss_test]
    ss_taste_dists = [1.0 - float(np.dot(taste_np[a], taste_np[b])) for a, b in ss_test]
    cb_taste_mean = float(np.mean(cb_taste_dists))
    ss_taste_mean = float(np.mean(ss_taste_dists))
    disentangle_ratio = float(ss_taste_mean / (cb_taste_mean + 0.05))

    aes_eval = test_idx[np.isin(groups[test_idx], ["aescode_website", "aescode_component"])]
    slop_within_aes = float(roc_auc_score(slop_labels[aes_eval].astype(int), slop_np[aes_eval]))

    aes_mask = np.isin(groups, ["aescode_website", "aescode_component"])
    cal_mask = groups == "calibration_clean"
    return {
        "craft_mae": craft_mae,
        "craft_auroc_ge_075": craft_auroc,
        "cb_n": len(cb_test),
        "cb_taste_dist": cb_taste_mean,
        "ss_n": len(ss_test),
        "ss_craft_diff": float(np.mean(ss_craft_diffs)),
        "ss_taste_dist": ss_taste_mean,
        "disentanglement_ratio": disentangle_ratio,
        "slop_auroc_within_aes": slop_within_aes,
        "uncertainty_mean_aes": float(np.mean(std_np[aes_mask])),
        "uncertainty_mean_cal": float(np.mean(std_np[cal_mask])),
        "_raw_cb_t": cb_taste_dists,
    }


def _load_webdev_data(device: torch.device) -> dict[str, object]:
    manifest = json.loads(WEBDEV_MANIFEST.read_text(encoding="utf-8"))
    pairs = list(manifest["pairs"])
    png_paths: list[Path] = []
    html_paths: list[Path | None] = []
    for pair in pairs:
        png_paths.append(Path(str(pair["a"]["png_path"])))
        html_paths.append(Path(str(pair["html_a"])))
        png_paths.append(Path(str(pair["b"]["png_path"])))
        html_paths.append(Path(str(pair["html_b"])))

    cache_key = f"webdev:{len(pairs)}"
    if WEBDEV_EMBS.is_file():
        cached = np.load(WEBDEV_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached webdev embeddings ({len(pairs)} pairs)")
            dino_wire = cached["dino_wire"]
            siglip_rgb = cached["siglip_rgb"]
            dom_stats = cached["dom_stats"]
            palettes = cached["palettes"]
        else:
            dino_wire, siglip_rgb, dom_stats, palettes = _encode_dual_views(png_paths, html_paths, device)
            np.savez_compressed(
                WEBDEV_EMBS,
                key=cache_key,
                dino_wire=dino_wire,
                siglip_rgb=siglip_rgb,
                dom_stats=dom_stats,
                palettes=palettes,
            )
    else:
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

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_pairs, test_pairs = next(splitter.split(winners, winners, groups=sessions))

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
    }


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
    if TASTE_EMBS.is_file():
        cached = np.load(TASTE_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached TASTE embeddings ({len(valid_paths)} images)")
            dino_wire = cached["dino_wire"]
            siglip_rgb = cached["siglip_rgb"]
            dom_stats = cached["dom_stats"]
            palettes = cached["palettes"]
        else:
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
    else:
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

    path_to_idx = {rel_path: i for i, rel_path in enumerate(valid_paths)}
    phi_struct = _unit_concat(dino_wire, dom_stats, weight=0.75)
    phi_surf = _unit_concat(siglip_rgb, palettes, weight=0.35)

    pair_records: list[tuple[int, int, str, str, str]] = []
    # Map (prompt_id, dimension, frozenset(img_a, img_b)) -> list of preferred winner indices for contested detection.
    pair_votes: dict[tuple[str, str, int, int], list[int]] = collections.defaultdict(list)
    grouped = frame.groupby(["prompt_id", "evaluator_id", "dimension"])
    for (prompt_id, evaluator_id, dimension), group_df in grouped:
        rows = [
            (int(row["rank"]), path_to_idx[str(row["image_path"])])
            for _, row in group_df.iterrows()
            if str(row["image_path"]) in path_to_idx and pd.notna(row["rank"])
        ]
        rows.sort(key=lambda entry: entry[0])
        for first in range(len(rows)):
            for second in range(first + 1, len(rows)):
                rank_a, img_a = rows[first]
                rank_b, img_b = rows[second]
                if rank_a == rank_b or img_a == img_b:
                    continue
                pair_records.append((img_a, img_b, str(evaluator_id), str(prompt_id), str(dimension)))
                low, high = (img_a, img_b) if img_a < img_b else (img_b, img_a)
                pair_votes[(str(prompt_id), str(dimension), low, high)].append(img_a)

    contested_keys = {
        key for key, votes in pair_votes.items() if len(set(votes)) > 1
    }

    prompt_ids = np.array([rec[3] for rec in pair_records])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, test_idx = next(splitter.split(np.arange(len(pair_records)), groups=prompt_ids))

    is_contested = np.array(
        [
            (rec[3], rec[4], min(rec[0], rec[1]), max(rec[0], rec[1])) in contested_keys
            for rec in pair_records
        ],
        dtype=bool,
    )
    print(
        f"TASTE pairs: total={len(pair_records)}, train={len(train_idx)}, test={len(test_idx)}, "
        f"contested_test={int(np.sum(is_contested[test_idx]))}"
    )
    return {
        "n_images": len(valid_paths),
        "phi_struct": phi_struct,
        "phi_surf": phi_surf,
        "siglip_rgb": siglip_rgb,
        "pairs": pair_records,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "is_contested": is_contested,
    }


def _train_joint_head(
    p2a_tensors: dict[str, object],
    webdev_tensors: dict[str, object],
    taste_tensors: dict[str, object],
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 260,
    lr: float = 2e-3,
    lam_webdev: float = 0.75,
    lam_taste: float = 0.40,
) -> tuple[PlanishUIHead, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    phi_struct = p2a_tensors["phi_struct"]
    phi_surf = p2a_tensors["phi_surf"]
    head = PlanishUIHead(
        struct_dim=phi_struct.shape[1],
        surf_dim=phi_surf.shape[1],
        hidden_dim=64,
        taste_dim=32,
        dropout=0.15,
    ).to(device)
    # Auxiliary linear preference direction on 32-dim unit taste sphere (used only during training).
    web_pref_vec = torch.nn.Parameter(torch.randn(32, device=device) * 0.1)
    taste_pref_vec = torch.nn.Parameter(torch.randn(32, device=device) * 0.1)
    optimizer = torch.optim.AdamW([*head.parameters(), web_pref_vec, taste_pref_vec], lr=lr, weight_decay=1e-2)

    train_idx = p2a_tensors["train_idx"]
    slop_idx = p2a_tensors["slop_train_idx"]
    v_det = p2a_tensors["v_det"]
    slop_labels = p2a_tensors["slop_labels"]
    cb_src = p2a_tensors["cb_src"]
    cb_dst = p2a_tensors["cb_dst"]
    ss_src = p2a_tensors["ss_src"]
    ss_dst = p2a_tensors["ss_dst"]

    wd_struct = webdev_tensors["phi_struct"]
    wd_surf = webdev_tensors["phi_surf"]
    wd_win_idx = webdev_tensors["win_idx"]
    wd_lose_idx = webdev_tensors["lose_idx"]

    ts_struct = taste_tensors["phi_struct"]
    ts_surf = taste_tensors["phi_surf"]
    ts_win_all = taste_tensors["win_idx"]
    ts_lose_all = taste_tensors["lose_idx"]
    generator = np.random.default_rng(seed)

    for _ in range(epochs):
        head.train()
        optimizer.zero_grad()

        craft_pred, taste_pred, _, _ = head(phi_struct[train_idx], phi_surf[train_idx])
        craft_loss = functional.binary_cross_entropy(torch.clamp(craft_pred, 1e-5, 1.0 - 1e-5), v_det[train_idx])

        _, _, slop_pred, _ = head(phi_struct[slop_idx], phi_surf[slop_idx])
        slop_loss = functional.binary_cross_entropy(torch.clamp(slop_pred, 1e-5, 1.0 - 1e-5), slop_labels[slop_idx])

        taste_std = torch.sqrt(torch.var(taste_pred, dim=0) + 1e-6)
        spread_loss = torch.mean(torch.relu(0.12 - taste_std))

        c_src, t_src, _, _ = head(phi_struct[ss_src], phi_surf[ss_src])
        c_dst, t_dst, _, _ = head(phi_struct[ss_dst], phi_surf[ss_dst])
        ss_sep = torch.mean(torch.relu(torch.sum(t_src * t_dst, dim=-1)) ** 2)
        ss_craft_inv = torch.mean((c_src - c_dst) ** 2)

        _, cb_t_src, _, _ = head(phi_struct[cb_src], phi_surf[cb_src])
        _, cb_t_dst, _, _ = head(phi_struct[cb_dst], phi_surf[cb_dst])
        cb_taste_inv = torch.mean(1.0 - torch.sum(cb_t_src * cb_t_dst, dim=-1))

        # Real human webdev pairwise Bradley-Terry loss on unit taste sphere.
        wd_loss = craft_loss.new_tensor(0.0)
        if len(wd_win_idx) > 0:
            _, wd_t_win, _, _ = head(wd_struct[wd_win_idx], wd_surf[wd_win_idx])
            _, wd_t_lose, _, _ = head(wd_struct[wd_lose_idx], wd_surf[wd_lose_idx])
            wd_logits = torch.sum((wd_t_win - wd_t_lose) * web_pref_vec.unsqueeze(0), dim=-1) * 4.0
            wd_loss = functional.softplus(-wd_logits).mean()

        # Mini-batch pro designer TASTE pairwise Bradley-Terry loss.
        ts_loss = craft_loss.new_tensor(0.0)
        if len(ts_win_all) > 0:
            batch_pick = generator.choice(len(ts_win_all), size=min(256, len(ts_win_all)), replace=False)
            pick_t = torch.tensor(batch_pick, dtype=torch.long, device=device)
            w_idx = ts_win_all[pick_t]
            l_idx = ts_lose_all[pick_t]
            _, ts_t_win, _, _ = head(ts_struct[w_idx], ts_surf[w_idx])
            _, ts_t_lose, _, _ = head(ts_struct[l_idx], ts_surf[l_idx])
            ts_logits = torch.sum((ts_t_win - ts_t_lose) * taste_pref_vec.unsqueeze(0), dim=-1) * 4.0
            ts_loss = functional.softplus(-ts_logits).mean()

        total_loss = (
            craft_loss
            + 0.6 * slop_loss
            + 0.5 * spread_loss
            + 1.5 * ss_sep
            + 2.0 * ss_craft_inv
            + 1.0 * cb_taste_inv
            + lam_webdev * wd_loss
            + lam_taste * ts_loss
        )
        total_loss.backward()
        optimizer.step()

    head.eval()
    return head, web_pref_vec.detach().cpu().numpy()


def _eval_personalized_taste(
    embeddings: np.ndarray,
    pairs: list[tuple[int, int, str, str, str]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    is_contested: np.ndarray,
    label: str,
) -> dict[str, object]:
    """Compare global consensus BT vs consensus + per-designer prototype z_u on unseen prompts."""
    x_train = np.vstack([embeddings[pairs[i][0]] - embeddings[pairs[i][1]] for i in train_idx])
    y_train = np.ones(len(train_idx), dtype=np.int64)
    # Mirror pairs so zero-intercept LogisticRegression learns clean anti-symmetric BT vector.
    x_sym = np.vstack([x_train, -x_train])
    y_sym = np.concatenate([y_train, np.zeros(len(train_idx), dtype=np.int64)])
    clf = LogisticRegression(fit_intercept=False, C=2.0, max_iter=500, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn C keyword
    clf.fit(x_sym, y_sym)
    w_cons = clf.coef_[0]
    w_cons = w_cons / (np.linalg.norm(w_cons) + 1e-8)

    # Build per-designer unit prototype vectors from TRAIN prompts ONLY.
    designer_sums: dict[str, np.ndarray] = {}
    for i in train_idx:
        win_idx, lose_idx, evaluator_id, _, _ = pairs[i]
        delta = embeddings[win_idx] - embeddings[lose_idx]
        if evaluator_id not in designer_sums:
            designer_sums[evaluator_id] = np.zeros_like(delta, dtype=np.float64)
        designer_sums[evaluator_id] += delta
    designer_proto: dict[str, np.ndarray] = {}
    for evaluator_id, total_vec in designer_sums.items():
        designer_proto[evaluator_id] = total_vec / (np.linalg.norm(total_vec) + 1e-8)

    cons_correct = np.zeros(len(test_idx), dtype=bool)
    pers_correct = np.zeros(len(test_idx), dtype=bool)
    for pos, pair_pos in enumerate(test_idx):
        win_idx, lose_idx, evaluator_id, _, _ = pairs[pair_pos]
        delta = embeddings[win_idx] - embeddings[lose_idx]
        score_cons = float(np.dot(w_cons, delta))
        cons_correct[pos] = score_cons > 0.0
        proto = designer_proto.get(evaluator_id, np.zeros_like(w_cons))
        score_pers = float(np.dot(0.65 * w_cons + 0.35 * proto, delta))
        pers_correct[pos] = score_pers > 0.0

    contested_mask = is_contested[test_idx]
    mcnemar = _mcnemar_exact(pers_correct, cons_correct)
    mcnemar_contested = _mcnemar_exact(pers_correct[contested_mask], cons_correct[contested_mask]) if np.any(contested_mask) else None
    print(
        f"  [{label}] consensus={float(np.mean(cons_correct)):.4f} "
        f"(contested={float(np.mean(cons_correct[contested_mask])):.4f}) | "
        f"per_designer={float(np.mean(pers_correct)):.4f} "
        f"(contested={float(np.mean(pers_correct[contested_mask])):.4f}) | "
        f"McNemar p={mcnemar['p_value']:.4f}"
    )
    return {
        "consensus_acc": float(np.mean(cons_correct)),
        "consensus_contested_acc": float(np.mean(cons_correct[contested_mask])) if np.any(contested_mask) else None,
        "per_designer_acc": float(np.mean(pers_correct)),
        "per_designer_contested_acc": float(np.mean(pers_correct[contested_mask])) if np.any(contested_mask) else None,
        "mcnemar_pers_vs_cons": mcnemar,
        "mcnemar_contested_pers_vs_cons": mcnemar_contested,
        "_cons_correct": cons_correct,
        "_pers_correct": pers_correct,
    }


def _strip_private(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if not key.startswith("_")}


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    p2a = _load_phase2a_state()
    webdev = _load_webdev_data(device)
    taste = _load_taste_data(device)

    # Load active Phase 2A v2 baseline checkpoint for exact comparison.
    baseline_ens, _ = load_ensemble_safetensors(ACTIVE_CKPT, device=str(device))
    baseline_ens.eval()
    p2a_baseline = _evaluate_phase2a_metrics(baseline_ens, p2a, device)
    print("Phase 2A v2 baseline guard:", json.dumps(_strip_private(p2a_baseline), indent=2))

    # Build CUDA tensors.
    p2a_tensors = {
        "phi_struct": torch.tensor(p2a["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(p2a["phi_surf"], dtype=torch.float32, device=device),
        "v_det": torch.tensor(p2a["v_det"], dtype=torch.float32, device=device),
        "slop_labels": torch.tensor(p2a["slop_labels"], dtype=torch.float32, device=device),
        "train_idx": torch.tensor(p2a["train_idx"], dtype=torch.long, device=device),
        "slop_train_idx": torch.tensor(p2a["slop_train_idx"], dtype=torch.long, device=device),
        "cb_src": torch.tensor([pair[0] for pair in p2a["cb_train"]], dtype=torch.long, device=device),
        "cb_dst": torch.tensor([pair[1] for pair in p2a["cb_train"]], dtype=torch.long, device=device),
        "ss_src": torch.tensor([pair[0] for pair in p2a["ss_train"]], dtype=torch.long, device=device),
        "ss_dst": torch.tensor([pair[1] for pair in p2a["ss_train"]], dtype=torch.long, device=device),
    }

    winners = webdev["winners"]
    wd_tr = webdev["train_pairs"]
    wd_te = webdev["test_pairs"]
    win_indices = [2 * int(i) if winners[i] == 1 else (2 * int(i) + 1) for i in wd_tr]
    lose_indices = [(2 * int(i) + 1) if winners[i] == 1 else 2 * int(i) for i in wd_tr]
    webdev_tensors = {
        "phi_struct": torch.tensor(webdev["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(webdev["phi_surf"], dtype=torch.float32, device=device),
        "win_idx": torch.tensor(win_indices, dtype=torch.long, device=device),
        "lose_idx": torch.tensor(lose_indices, dtype=torch.long, device=device),
    }

    taste_pairs = taste["pairs"]
    taste_tr = taste["train_idx"]
    taste_te = taste["test_idx"]
    taste_tensors = {
        "phi_struct": torch.tensor(taste["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(taste["phi_surf"], dtype=torch.float32, device=device),
        "win_idx": torch.tensor([taste_pairs[i][0] for i in taste_tr], dtype=torch.long, device=device),
        "lose_idx": torch.tensor([taste_pairs[i][1] for i in taste_tr], dtype=torch.long, device=device),
    }

    # Train K=5 joint Phase 2B ensemble.
    joint_ens = PlanishUIEnsemble(
        p2a["phi_struct"].shape[1],
        p2a["phi_surf"].shape[1],
        n_members=5,
        hidden_dim=64,
        taste_dim=32,
    ).to(device)
    pref_vecs: list[np.ndarray] = []
    for member_index in range(5):
        head, pref_vec = _train_joint_head(
            p2a_tensors,
            webdev_tensors,
            taste_tensors,
            device,
            seed=SEED + member_index,
        )
        joint_ens.members[member_index] = head
        pref_vecs.append(pref_vec)
    joint_ens.eval()
    p2a_joint = _evaluate_phase2a_metrics(joint_ens, p2a, device)
    print("Phase 2B joint P2A regression guard:", json.dumps(_strip_private(p2a_joint), indent=2))

    # Experiment 1: arena-webdev-preferences held-out test.
    siglip_wd = webdev["siglip_rgb"]
    v_det_a = webdev["v_det_a"]
    v_det_b = webdev["v_det_b"]
    cm_mask_te = webdev["craft_matched"][wd_te]
    y_te = winners[wd_te]

    craft_scores_te = v_det_a[wd_te] - v_det_b[wd_te]
    craft_preds_te = np.where(craft_scores_te > 0.0, 1, np.where(craft_scores_te < 0.0, 0, -1))
    craft_correct_te = np.where(craft_preds_te == -1, False, craft_preds_te == y_te)
    craft_acc_all = float(np.mean(np.where(craft_preds_te == -1, 0.5, (craft_preds_te == y_te).astype(float))))
    craft_acc_cm = (
        float(np.mean(np.where(craft_preds_te[cm_mask_te] == -1, 0.5, (craft_preds_te[cm_mask_te] == y_te[cm_mask_te]).astype(float))))
        if np.any(cm_mask_te)
        else None
    )

    x_sig_tr = np.vstack([siglip_wd[2 * int(i)] - siglip_wd[2 * int(i) + 1] for i in wd_tr])
    x_sig_te = np.vstack([siglip_wd[2 * int(i)] - siglip_wd[2 * int(i) + 1] for i in wd_te])
    sig_clf = LogisticRegression(fit_intercept=False, C=2.0, max_iter=500, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn C keyword
    sig_clf.fit(x_sig_tr, winners[wd_tr])
    sig_preds_te = sig_clf.predict(x_sig_te)
    sig_correct_te = sig_preds_te == y_te

    def _encode_webdev_ens(ens: PlanishUIEnsemble) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad():
            c_out, _, t_out, s_out = ens.predict(webdev_tensors["phi_struct"], webdev_tensors["phi_surf"])
        return c_out.cpu().numpy(), t_out.cpu().numpy(), s_out.cpu().numpy()

    def _fit_eval_frozen_bt(ens: PlanishUIEnsemble) -> tuple[dict[str, object], np.ndarray]:
        c_np, t_np, s_np = _encode_webdev_ens(ens)
        feats_tr = np.vstack(
            [
                np.concatenate([t_np[2 * int(i)] - t_np[2 * int(i) + 1], [c_np[2 * int(i)] - c_np[2 * int(i) + 1], s_np[2 * int(i)] - s_np[2 * int(i) + 1]]])
                for i in wd_tr
            ]
        )
        feats_te = np.vstack(
            [
                np.concatenate([t_np[2 * int(i)] - t_np[2 * int(i) + 1], [c_np[2 * int(i)] - c_np[2 * int(i) + 1], s_np[2 * int(i)] - s_np[2 * int(i) + 1]]])
                for i in wd_te
            ]
        )
        clf = LogisticRegression(fit_intercept=False, C=1.5, max_iter=500, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn C keyword
        clf.fit(feats_tr, winners[wd_tr])
        preds = clf.predict(feats_te)
        correct = preds == y_te
        return {
            "acc_all": float(np.mean(correct)),
            "acc_craft_matched": float(np.mean(correct[cm_mask_te])) if np.any(cm_mask_te) else None,
            "mcnemar_vs_craft": _mcnemar_exact(correct, craft_correct_te),
            "mcnemar_vs_siglip": _mcnemar_exact(correct, sig_correct_te),
        }, correct

    p2a_wd_metrics, _ = _fit_eval_frozen_bt(baseline_ens)
    joint_wd_metrics, joint_correct_te = _fit_eval_frozen_bt(joint_ens)

    # Experiment 2: purvanshi/TASTE per-designer private taste on unseen prompts (FULL 644 images).
    with torch.no_grad():
        taste_emb_p2a = baseline_ens.predict(taste_tensors["phi_struct"], taste_tensors["phi_surf"])[2].cpu().numpy()
        taste_emb_joint = joint_ens.predict(taste_tensors["phi_struct"], taste_tensors["phi_surf"])[2].cpu().numpy()
    taste_sig_eval = _eval_personalized_taste(
        taste["siglip_rgb"], taste_pairs, taste_tr, taste_te, taste["is_contested"], "raw_siglip"
    )
    taste_p2a_eval = _eval_personalized_taste(
        taste_emb_p2a, taste_pairs, taste_tr, taste_te, taste["is_contested"], "phase2a_v2_frozen"
    )
    taste_joint_eval = _eval_personalized_taste(
        taste_emb_joint, taste_pairs, taste_tr, taste_te, taste["is_contested"], "planish_v02_joint"
    )

    # Honest checkpoint promotion gate: must hold Phase 2A guardrails AND beat craft_only + frozen Phase 2A v2 on webdev.
    passes_guardrails = (
        float(p2a_joint["craft_auroc_ge_075"]) >= 0.95
        and float(p2a_joint["disentanglement_ratio"]) >= 8.0
        and float(p2a_joint["slop_auroc_within_aes"]) >= 0.94
        and float(p2a_joint["ss_craft_diff"]) <= 0.05
    )
    beats_craft = float(joint_wd_metrics["acc_all"]) > craft_acc_all
    beats_p2a_frozen = float(joint_wd_metrics["acc_all"]) > float(p2a_wd_metrics["acc_all"])
    promoted = bool(passes_guardrails and beats_craft and beats_p2a_frozen)
    save_target = ACTIVE_CKPT if promoted else EXP_CKPT

    metadata = {
        "license": "Apache-2.0 / MIT / CC-BY-4.0 compatible",
        "training_data": (
            f"AesCode-358K (n=120) + cal (n=12) + DOM CF (CB=145, SS=150) + "
            f"arena-webdev-preferences ({webdev['n_pairs']} pairs) + TASTE (10 pro designers)"
        ),
        "struct_backbone": DINO_MODEL,
        "surf_backbone": SIGLIP_MODEL,
        "promoted_as_active": promoted,
        "webdev_test_acc_all": joint_wd_metrics["acc_all"],
        "taste_per_designer_acc": taste_joint_eval["per_designer_acc"],
        "p2a_craft_auroc": p2a_joint["craft_auroc_ge_075"],
        "p2a_disentanglement_ratio": p2a_joint["disentanglement_ratio"],
    }
    save_ensemble_safetensors(joint_ens, save_target, metadata=metadata)

    output = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "promoted_as_active_checkpoint": promoted,
        "passes_p2a_guardrails": bool(passes_guardrails),
        "beats_craft_only_webdev": bool(beats_craft),
        "beats_p2a_frozen_webdev": bool(beats_p2a_frozen),
        "saved_checkpoint": str(save_target.relative_to(REPO_ROOT)),
        "p2a_baseline_v2": _strip_private(p2a_baseline),
        "p2a_joint_v02": _strip_private(p2a_joint),
        "webdev_arena": {
            "total_pairs": int(webdev["n_pairs"]),
            "train_pairs": int(len(wd_tr)),
            "test_pairs": int(len(wd_te)),
            "test_craft_matched_pairs": int(np.sum(cm_mask_te)),
            "craft_only_vdet": {"acc_all": craft_acc_all, "acc_craft_matched": craft_acc_cm},
            "raw_siglip_bt": {
                "acc_all": float(np.mean(sig_correct_te)),
                "acc_craft_matched": float(np.mean(sig_correct_te[cm_mask_te])) if np.any(cm_mask_te) else None,
            },
            "phase2a_v2_frozen_bt": p2a_wd_metrics,
            "planish_v02_joint_bt": joint_wd_metrics,
        },
        "taste_pro_designers": {
            "total_images": int(taste["n_images"]),
            "total_pairs": int(len(taste_pairs)),
            "train_pairs": int(len(taste_tr)),
            "test_pairs": int(len(taste_te)),
            "test_contested_pairs": int(np.sum(taste["is_contested"][taste_te])),
            "raw_siglip": _strip_private(taste_sig_eval),
            "phase2a_v2_frozen": _strip_private(taste_p2a_eval),
            "planish_v02_joint": _strip_private(taste_joint_eval),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Phase 2B Summary ===")
    print(f"Promoted to active planish_ui_permissive.safetensors: {promoted} (guardrails={passes_guardrails}, beats_craft={beats_craft})")
    print("Webdev Arena:", json.dumps(output["webdev_arena"], indent=2))
    print("TASTE Pro Designers:", json.dumps(output["taste_pro_designers"], indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
