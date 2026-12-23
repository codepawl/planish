"""Pilot 0.5C: Test Unit-Sphere SPL + Variance Floor & Calibrated Dual-View Fusion.

Reuses cached Pilot 0.5A PRISM embeddings (zero re-encoding) and cached Pilot 0.5B
AesCode-358K loupe renders/reports on RTX 3060 CUDA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoImageProcessor, AutoModel

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planish.scoring import craft_matched_swap_weight
from planish.ui_features import (
    compute_loupe_vdet,
    extract_html_structural_stats,
    extract_palette_moments,
    fuse_dual_density,
    make_wireframe_view,
    quantile_knn_density,
)

PRISM_PATH = REPO_ROOT / "planish" / "data" / "prism" / "utterances.jsonl"
PRISM_CACHE = REPO_ROOT / "planish" / "data" / "prism" / "bge_small_prism.npz"
PILOT05A_PATH = REPO_ROOT / "planish" / "results" / "pilot05a_text_prism.json"
SLICE_DIR = REPO_ROOT / "planish" / "data" / "aescode_slice"
CURATED_DIR = REPO_ROOT / "planish" / "data" / "ui_pilot"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot05c_ablation_fixes.json"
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


def _wilson_ci(correct: int, total: int, z_score: float = 1.959964) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    prop = correct / total
    denom = 1.0 + (z_score**2) / total
    center = (prop + (z_score**2) / (2.0 * total)) / denom
    half_width = (
        z_score * np.sqrt((prop * (1.0 - prop) + (z_score**2) / (4.0 * total)) / total) / denom
    )
    return [float(max(0.0, center - half_width)), float(min(1.0, center + half_width))]


def _exact_mcnemar(preds_a: np.ndarray, preds_b: np.ndarray) -> dict[str, float | int]:
    a_only = int(np.sum((preds_a == 1) & (preds_b == 0)))
    b_only = int(np.sum((preds_a == 0) & (preds_b == 1)))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def _summarize(correct_vec: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
    hits = int(np.sum(correct_vec))
    total = int(len(correct_vec))
    out: dict[str, object] = {
        "accuracy": float(hits / total) if total else 0.0,
        "hits": hits,
        "total": total,
        "wilson_95_ci": _wilson_ci(hits, total),
    }
    if extra:
        out.update(extra)
    return out


def _build_prism_pairs(max_pairs_per_user: int = 12) -> pd.DataFrame:
    """Exact mirror of Pilot 0.5A pair builder so cached embeddings align 1:1."""
    turn_groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    with PRISM_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            key = (str(record["user_id"]), str(record["conversation_id"]), int(record["turn"]))
            turn_groups.setdefault(key, []).append(record)

    pairs_by_user: dict[str, list[dict[str, object]]] = {}
    for (user_id, conv_id, turn_num), items in turn_groups.items():
        if len(items) < 2:
            continue
        chosen_list = [item for item in items if item.get("if_chosen") is True]
        rejected_list = [item for item in items if item.get("if_chosen") is not True]
        if not chosen_list or not rejected_list:
            continue
        chosen_item = chosen_list[0]
        chosen_score = chosen_item.get("score")
        chosen_text = str(chosen_item.get("model_response", "")).strip()
        if chosen_score is None or not chosen_text:
            continue
        for other in rejected_list:
            other_score = other.get("score")
            other_text = str(other.get("model_response", "")).strip()
            if other_score is None or not other_text or chosen_score <= other_score:
                continue
            pairs_by_user.setdefault(user_id, []).append(
                {
                    "user_id": user_id,
                    "conv_id": conv_id,
                    "turn": turn_num,
                    "score_gap": float(chosen_score - other_score),
                    "chosen": chosen_text,
                    "rejected": other_text,
                }
            )

    rng = np.random.default_rng(SEED)
    filtered: list[dict[str, object]] = []
    for user_id in sorted(pairs_by_user.keys()):
        user_pairs = pairs_by_user[user_id]
        if len(user_pairs) < 4:
            continue
        user_pairs.sort(key=lambda item: (str(item["conv_id"]), int(item["turn"]), -float(item["score_gap"])))
        if len(user_pairs) > max_pairs_per_user:
            keep = sorted(rng.choice(len(user_pairs), size=max_pairs_per_user, replace=False).tolist())
            user_pairs = [user_pairs[pos] for pos in keep]
        filtered.extend(user_pairs)
    return pd.DataFrame(filtered)


class UnitSphereSetEncoder(nn.Module):
    """L2-normalized SPL user encoder preventing Euclidean amplitude collapse."""

    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.pair_encoder = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden, bias=False),
        )
        self.query_proj = nn.Linear(dim, hidden, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.35))

    def encode_support_unit(
        self,
        support_deltas: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.pair_encoder(support_deltas)
        if weights is None:
            pooled = torch.mean(encoded, dim=0)
        else:
            denom = torch.sum(weights) + 1e-6
            pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=0) / denom
        return functional.normalize(pooled, p=2, dim=0, eps=1e-6)

    def score_query(self, user_unit: torch.Tensor, query_deltas: torch.Tensor) -> torch.Tensor:
        query_unit = functional.normalize(self.query_proj(query_deltas), p=2, dim=-1, eps=1e-6)
        return self.scale * torch.sum(query_unit * user_unit.unsqueeze(0), dim=-1)


def _train_unit_sphere_spl(
    bundles_tr: list[dict[str, torch.Tensor]],
    bundles_va: list[dict[str, torch.Tensor]],
    bundles_te: list[dict[str, torch.Tensor]],
    dim: int,
    device: torch.device,
    *,
    craft_matched: bool,
    epochs: int = 40,
    lr: float = 2e-3,
    mirror_weight: float = 0.25,
    var_weight: float = 0.50,
    target_std: float = 0.10,
) -> tuple[np.ndarray, float, dict[str, float]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = UnitSphereSetEncoder(dim=dim, hidden=64, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(SEED)

    best_val = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(bundles_tr))
        for start in range(0, len(order), 64):
            batch_ids = order[start : start + 64]
            optimizer.zero_grad()
            bt_losses = []
            mirror_losses = []
            batch_z_pos = []
            for user_index in batch_ids:
                bundle = bundles_tr[int(user_index)]
                sup_delta = bundle["sup_delta"]
                qry_delta = bundle["qry_delta"]
                qry_cons = bundle["qry_cons"]
                sup_w = bundle["sup_cm_weight"] if craft_matched else None

                z_pos = model.encode_support_unit(sup_delta, sup_w)
                z_neg = model.encode_support_unit(-sup_delta, sup_w)
                batch_z_pos.append(z_pos)

                logits_pos = qry_cons + model.score_query(z_pos, qry_delta)
                logits_neg = (-qry_cons) + model.score_query(z_neg, -qry_delta)
                bt_pos = functional.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
                bt_neg = functional.binary_cross_entropy_with_logits(logits_neg, torch.zeros_like(logits_neg))
                bt_losses.append(0.5 * (bt_pos + bt_neg))

                # Unit-sphere cosine mirroring: z_pos and z_neg must point strictly opposite.
                cos_sim = torch.sum(z_pos * z_neg)
                w_scale = torch.mean(sup_w) if sup_w is not None else 1.0
                mirror_losses.append(w_scale * (1.0 + cos_sim))

            z_stack = torch.stack(batch_z_pos, dim=0)
            per_dim_std = torch.sqrt(torch.var(z_stack, dim=0) + 1e-6)
            var_loss = torch.mean(torch.relu(target_std - per_dim_std))
            loss = (
                torch.stack(bt_losses).mean()
                + mirror_weight * torch.stack(mirror_losses).mean()
                + var_weight * var_loss
            )
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            hits = 0
            total = 0
            with torch.no_grad():
                for bundle in bundles_va:
                    sup_w = bundle["sup_cm_weight"] if craft_matched else None
                    z_user = model.encode_support_unit(bundle["sup_delta"], sup_w)
                    scores = bundle["qry_cons"] + model.score_query(z_user, bundle["qry_delta"])
                    hits += int(torch.sum(scores > 0.0).item())
                    total += int(len(scores))
            val_acc = hits / max(1, total)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds = []
    latents = []
    flip_hits = 0
    flip_total = 0
    with torch.no_grad():
        for bundle in bundles_te:
            sup_w = bundle["sup_cm_weight"] if craft_matched else None
            z_pos = model.encode_support_unit(bundle["sup_delta"], sup_w)
            z_neg = model.encode_support_unit(-bundle["sup_delta"], sup_w)
            resid_pos = model.score_query(z_pos, bundle["qry_delta"])
            resid_neg = model.score_query(z_neg, bundle["qry_delta"])
            scores = bundle["qry_cons"] + resid_pos
            test_preds.append((scores > 0.0).cpu().numpy().astype(int))
            latents.append(z_pos.cpu().numpy())
            flip_hits += int(torch.sum((resid_pos * resid_neg) < 0.0).item())
            flip_total += int(len(resid_pos))

    latent_mat = np.vstack(latents)
    sim = latent_mat @ latent_mat.T
    off_diag = sim[~np.eye(len(latent_mat), dtype=bool)]
    diagnostics = {
        "user_latent_mean_std": float(np.mean(np.std(latent_mat, axis=0))),
        "user_latent_mean_norm": float(np.mean(np.linalg.norm(latent_mat, axis=1))),
        "user_latent_mean_offdiag_cos": float(np.mean(off_diag)),
        "counter_support_resid_flip_rate": float(flip_hits / max(1, flip_total)),
        "learned_scale": float(model.scale.item()),
    }
    return np.concatenate(test_preds), float(best_val), diagnostics


def _run_part1_prism_fix(device: torch.device) -> dict[str, object]:
    print("\n================ PART 1: UNIT-SPHERE SPL ON CACHED PRISM ================")
    pair_df = _build_prism_pairs(max_pairs_per_user=12)
    cached = np.load(PRISM_CACHE)
    delta_all = (cached["chosen"] - cached["rejected"]).astype(np.float32)
    unique_users = sorted(pair_df["user_id"].unique().tolist())

    train_users, temp_users = train_test_split(unique_users, test_size=0.30, random_state=SEED)
    val_users, test_users = train_test_split(temp_users, test_size=0.50, random_state=SEED)

    train_indices = np.where(pair_df["user_id"].isin(set(train_users)).to_numpy())[0]
    rng = np.random.default_rng(SEED)
    signs_tr = rng.choice([-1.0, 1.0], size=len(train_indices))
    cons_clf = LogisticRegression(max_iter=500, fit_intercept=False, random_state=SEED)
    cons_clf.fit(delta_all[train_indices] * signs_tr[:, None], (signs_tr > 0).astype(int))
    w_cons = cons_clf.coef_[0].astype(np.float32)
    all_cons = delta_all @ w_cons
    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_cons, -30.0, 30.0)))
    all_cm_w = craft_matched_swap_weight(all_probs, 1.0 - all_probs, alpha_cm=3.0).astype(np.float32)

    def _bundles(users: list[str]) -> list[dict[str, torch.Tensor]]:
        out = []
        for user_id in users:
            indices = np.where((pair_df["user_id"] == user_id).to_numpy())[0]
            split_k = max(2, len(indices) // 2)
            sup_idx = indices[:split_k]
            qry_idx = indices[split_k:]
            if len(qry_idx) == 0:
                continue
            out.append(
                {
                    "sup_delta": torch.tensor(delta_all[sup_idx], dtype=torch.float32, device=device),
                    "qry_delta": torch.tensor(delta_all[qry_idx], dtype=torch.float32, device=device),
                    "qry_cons": torch.tensor(all_cons[qry_idx], dtype=torch.float32, device=device),
                    "sup_cm_weight": torch.tensor(all_cm_w[sup_idx], dtype=torch.float32, device=device),
                    "qry_abs_cons": np.abs(all_cons[qry_idx]),
                }
            )
        return out

    bundles_tr = _bundles(train_users)
    bundles_va = _bundles(val_users)
    bundles_te = _bundles(test_users)

    gap_median = float(np.median(np.concatenate([bundle["qry_abs_cons"] for bundle in bundles_va])))
    test_cons = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_te])
    high_gap_mask = np.abs(test_cons) >= gap_median
    contested_mask = ~high_gap_mask

    proto_va = np.concatenate([(bundle["qry_delta"] @ bundle["sup_delta"].mean(dim=0)).cpu().numpy() for bundle in bundles_va])
    cons_va = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_va])
    proto_te = np.concatenate([(bundle["qry_delta"] @ bundle["sup_delta"].mean(dim=0)).cpu().numpy() for bundle in bundles_te])
    best_alpha = 0.0
    best_blend_va = -1.0
    for alpha in np.linspace(0.0, 20.0, 41):
        acc = float(np.mean((cons_va + alpha * proto_va) > 0.0))
        if acc > best_blend_va:
            best_blend_va = acc
            best_alpha = float(alpha)

    preds_cons = (test_cons > 0.0).astype(int)
    preds_blend = ((test_cons + best_alpha * proto_te) > 0.0).astype(int)

    preds_unit_raw, val_raw, diag_raw = _train_unit_sphere_spl(
        bundles_tr, bundles_va, bundles_te, delta_all.shape[1], device, craft_matched=False
    )
    preds_unit_cm, val_cm, diag_cm = _train_unit_sphere_spl(
        bundles_tr, bundles_va, bundles_te, delta_all.shape[1], device, craft_matched=True
    )

    old_05a = json.loads(PILOT05A_PATH.read_text(encoding="utf-8"))
    old_spl_summary = old_05a["part_b_prism_multipair_spl"]["methods_test"]["trained_spl_raw_swap"]

    def _pack(preds: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
        payload = _summarize(preds, extra)
        payload["high_craft_gap"] = _summarize(preds[high_gap_mask])
        payload["craft_matched_contested"] = _summarize(preds[contested_mask])
        return payload

    methods = {
        "global_consensus_no_user": _pack(preds_cons),
        "consensus_plus_prototype": _pack(preds_blend, {"val_alpha": best_alpha, "val_acc": best_blend_va}),
        "old_spl_euclidean_collapsed_ref": {
            "accuracy": old_spl_summary["accuracy"],
            "high_craft_gap": old_spl_summary["high_craft_gap"],
            "craft_matched_contested": old_spl_summary["craft_matched_contested"],
            "diagnostics": old_spl_summary["diagnostics"],
        },
        "fixed_spl_unit_sphere_raw": _pack(preds_unit_raw, {"val_acc": val_raw, "diagnostics": diag_raw}),
        "fixed_spl_unit_sphere_craft_matched": _pack(preds_unit_cm, {"val_acc": val_cm, "diagnostics": diag_cm}),
    }

    for name, stats in methods.items():
        print(
            f"  {name:36s}: all={stats['accuracy']:.4f} "
            f"high_gap={stats['high_craft_gap']['accuracy']:.4f} "
            f"contested={stats['craft_matched_contested']['accuracy']:.4f}"
        )
    print("  Unit-sphere raw diag:", json.dumps(diag_raw))
    print("  Unit-sphere cm  diag:", json.dumps(diag_cm))

    mcnemar = {
        "unit_raw_vs_consensus": _exact_mcnemar(preds_unit_raw, preds_cons),
        "unit_cm_vs_consensus": _exact_mcnemar(preds_unit_cm, preds_cons),
        "unit_raw_vs_blend": _exact_mcnemar(preds_unit_raw, preds_blend),
        "unit_cm_vs_blend": _exact_mcnemar(preds_unit_cm, preds_blend),
        "unit_cm_vs_unit_raw": _exact_mcnemar(preds_unit_cm, preds_unit_raw),
    }
    print("  McNemar:", json.dumps(mcnemar, indent=2))
    return {"n_test_queries": int(len(test_cons)), "methods": methods, "mcnemar": mcnemar}


@torch.no_grad()
def _encode_dinov2(images: list[Image.Image], device: torch.device) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    model.eval()
    inputs = processor(images=images, return_tensors="pt").to(device)
    cls_emb = functional.normalize(model(**inputs).last_hidden_state[:, 0].float(), p=2, dim=1)
    out = cls_emb.cpu().numpy().astype(np.float32)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _encode_siglip(images: list[Image.Image], device: torch.device) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL)
    model = AutoModel.from_pretrained(SIGLIP_MODEL).to(device)
    model.eval()
    inputs = processor(images=images, return_tensors="pt").to(device)
    vision_out = model.get_image_features(**inputs)
    if not isinstance(vision_out, torch.Tensor):
        vision_out = vision_out.pooler_output
    normed = functional.normalize(vision_out.float(), p=2, dim=1)
    out = normed.cpu().numpy().astype(np.float32)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, weight: float) -> np.ndarray:
    p_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    s_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([p_norm, weight * s_norm])


def _run_part2_dual_view_fusion(device: torch.device) -> dict[str, object]:
    print("\n================ PART 2: LOUPE SEPARATION & DUAL-VIEW FUSION ================")
    proofs_dir = SLICE_DIR / "proofs"
    pages_dir = SLICE_DIR / "pages"
    items: list[dict[str, object]] = []
    for path in sorted(pages_dir.glob("aes_*.html")):
        group = "aescode_website" if path.stem.startswith("aes_web_") else "aescode_component"
        items.append({"id": path.stem, "group": group, "html_path": path})
    for path in sorted(CURATED_DIR.glob("craft_0*.html")):
        items.append({"id": path.stem, "group": "curated_distinct", "html_path": path})

    rgb_images: list[Image.Image] = []
    wire_images: list[Image.Image] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []
    craft_records: list[dict[str, object]] = []
    cliche_flags_aes: list[int] = []

    for item in items:
        proof_dir = proofs_dir / str(item["id"])
        report = json.loads((proof_dir / "loupe_report.json").read_text(encoding="utf-8"))
        craft = compute_loupe_vdet(report)
        craft_records.append(craft)
        with Image.open(proof_dir / "desktop-light.png") as raw_img:
            rgb = raw_img.convert("RGB").copy()
        rgb_images.append(rgb)
        wire_images.append(make_wireframe_view(rgb))
        palettes.append(extract_palette_moments(rgb))
        html_path = Path(str(item["html_path"]))
        dom_stats.append(extract_html_structural_stats(html_path))
        if item["group"] != "curated_distinct":
            lower = html_path.read_text(encoding="utf-8", errors="replace").lower()
            has_grad = ("linear-gradient" in lower) or ("radial-gradient" in lower) or ("bg-gradient" in lower)
            has_card_or_grid = (
                ("grid-cols-3" in lower)
                or ("repeat(3" in lower)
                or ("rounded-xl" in lower)
                or ("rounded-2xl" in lower)
            )
            cliche_flags_aes.append(1 if (has_grad and has_card_or_grid) else 0)

    dino_wire = _encode_dinov2(wire_images, device)
    siglip_rgb = _encode_siglip(rgb_images, device)
    phi_struct_full = _unit_concat(dino_wire, np.vstack(dom_stats), weight=0.75)
    phi_surf_full = _unit_concat(siglip_rgb, np.vstack(palettes), weight=0.35)

    groups = np.array([item["group"] for item in items])
    aes_mask = groups != "curated_distinct"
    y_aes = aes_mask.astype(int)
    aes_indices = np.where(aes_mask)[0]
    y_cliche_in_aes = np.array(cliche_flags_aes, dtype=int)

    rho_wire = quantile_knn_density(dino_wire, k_neighbors=3)
    rho_rgb = quantile_knn_density(siglip_rgb, k_neighbors=3)
    rho_struct_full = quantile_knn_density(phi_struct_full, k_neighbors=3)
    rho_surf_full = quantile_knn_density(phi_surf_full, k_neighbors=3)

    rho_in_wire = quantile_knn_density(dino_wire[aes_indices], k_neighbors=3)
    rho_in_rgb = quantile_knn_density(siglip_rgb[aes_indices], k_neighbors=3)
    rho_in_struct_full = quantile_knn_density(phi_struct_full[aes_indices], k_neighbors=3)
    rho_in_surf_full = quantile_knn_density(phi_surf_full[aes_indices], k_neighbors=3)

    fusion_configs = [
        ("max", "max", 0.50),
        ("weighted_0.50", "weighted", 0.50),
        ("weighted_0.65", "weighted", 0.65),
        ("weighted_0.80", "weighted", 0.80),
        ("geometric_0.65", "geometric", 0.65),
    ]
    fusion_results: dict[str, object] = {}
    for label, mode, w_struct in fusion_configs:
        vis_all = fuse_dual_density(rho_wire, rho_rgb, mode=mode, weight_struct=w_struct)
        full_all = fuse_dual_density(rho_struct_full, rho_surf_full, mode=mode, weight_struct=w_struct)
        vis_in = fuse_dual_density(rho_in_wire, rho_in_rgb, mode=mode, weight_struct=w_struct)
        full_in = fuse_dual_density(rho_in_struct_full, rho_in_surf_full, mode=mode, weight_struct=w_struct)
        fusion_results[label] = {
            "aes_vs_curated_visual_auroc": float(roc_auc_score(y_aes, vis_all)),
            "aes_vs_curated_full_auroc": float(roc_auc_score(y_aes, full_all)),
            "within_aes_visual_auroc": float(roc_auc_score(y_cliche_in_aes, vis_in)),
            "within_aes_full_auroc": float(roc_auc_score(y_cliche_in_aes, full_in)),
        }
        print(
            f"  {label:16s}: aes_vs_cur(vis={fusion_results[label]['aes_vs_curated_visual_auroc']:.3f}, "
            f"full={fusion_results[label]['aes_vs_curated_full_auroc']:.3f}) | "
            f"within_aes(vis={fusion_results[label]['within_aes_visual_auroc']:.3f}, "
            f"full={fusion_results[label]['within_aes_full_auroc']:.3f})"
        )

    aes_passed = [bool(craft_records[pos]["passed"]) for pos in aes_indices]
    cur_indices = np.where(~aes_mask)[0]
    cur_passed = [bool(craft_records[pos]["passed"]) for pos in cur_indices]
    total_warnings = int(sum(int(rec["n_warnings"]) for rec in craft_records))
    total_findings_cur = int(sum(int(craft_records[pos]["n_findings"]) for pos in cur_indices))
    print(
        f"  loupe separated: aes_pass={np.mean(aes_passed):.3f} ({sum(aes_passed)}/{len(aes_passed)}), "
        f"curated_pass={np.mean(cur_passed):.3f} ({sum(cur_passed)}/{len(cur_passed)}), "
        f"curated_total_findings={total_findings_cur}, total_warnings_all_46={total_warnings}"
    )

    return {
        "n_pages": len(items),
        "within_aes_counts": {
            "cliche": int(np.sum(y_cliche_in_aes == 1)),
            "non_cliche": int(np.sum(y_cliche_in_aes == 0)),
        },
        "loupe_findings_vs_warnings": {
            "aescode_pass_rate": float(np.mean(aes_passed)),
            "curated_pass_rate": float(np.mean(cur_passed)),
            "curated_total_findings": total_findings_cur,
            "total_warnings_all_46": total_warnings,
            "note": "craft_00_swiss and craft_03_dashboard had 4 real cramped-spacing findings each (left/right padding 0px on border-bottom rows), NOT advisory warnings.",
        },
        "fusion_comparison": fusion_results,
    }


def main() -> None:
    device = _get_device()
    part1 = _run_part1_prism_fix(device)
    part2 = _run_part2_dual_view_fusion(device)
    output = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "part1_unit_sphere_spl_prism": part1,
        "part2_dual_view_fusion_and_loupe": part2,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
