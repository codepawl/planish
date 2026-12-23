"""Phase 5B: Retrain `slop_head` with `dom_stats` Dropout + `M_canon` Frontier Sites.

Freezes `craft_proj`, `craft_head`, `taste_proj`, and `taste_refine` of
`planish_ui_permissive.safetensors` (`0.0000` Craft/Taste drift guaranteed) and
retrains ONLY `slop_head` across all `K=5` ensemble members using:
1. Phase 2A `slop_train_idx` with 50% random `dom_stats` dropout (zeroing the
   last 10 dims of `phi_struct` and re-normalizing identically to `_unit_concat`).
2. Strict `M_canon` split: `10` train sites (`y_slop=0`, `dom_stats=0`,
   upsampled `4x`) vs `5` untouched held-out sites (`linear`, `stripe`, `rauno`,
   `vercel`, `astro`).

Saves experimental weights ONLY to gitignored
`data/artifacts/planish_ui_phase5_slop_exp.safetensors` (never mutates active
production weights). Evaluates BEFORE vs AFTER on Phase 2A test `within_aes`
(full DOM and `dom_stats=0`), held-out 5 `M_canon` sites, and untouched OOD
Phase 3B / 4B / 4C modern LLM renders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import torch
import torch.nn.functional as functional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "research" / "scripts"))

import phase2a_ui_scale_cf as phase2a_mod
from planish.calibration import load_m_canon
from planish.inference import _unit_concat, get_ui_scorer
from planish.model import PlanishUIEnsemble, load_ensemble_safetensors, save_ensemble_safetensors
from planish.ui_features import compute_loupe_vdet, extract_html_structural_stats, extract_palette_moments, make_wireframe_view

ACTIVE_CHECKPOINT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
EXP_CHECKPOINT = REPO_ROOT / "data" / "artifacts" / "planish_ui_phase5_slop_exp.safetensors"
PHASE2A_CACHE = REPO_ROOT / "data" / "phase2a_cf" / "phase2a_dual_embs.npz"
M_CANON_PROOFS = REPO_ROOT / "data" / "m_canon" / "proofs"
OUT_JSON = REPO_ROOT / "research" / "results" / "phase5b_slop_url_retrain.json"

HELDOUT_M_CANON_IDS = {"linear", "stripe", "rauno", "vercel", "astro"}
SEED = 42
DOM_DROPOUT_PROB = 0.50
M_CANON_UPSAMPLE = 4
TRAIN_EPOCHS = 220
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3


def _load_phase2a_cached_dataset() -> dict[str, object]:
    base_pages = REPO_ROOT / "data" / "aescode_slice" / "pages"
    base_proofs = REPO_ROOT / "data" / "aescode_slice" / "proofs"
    cal_dir = REPO_ROOT / "fixtures" / "calibration"
    cf_html_dir = REPO_ROOT / "data" / "phase2a_cf" / "html"
    cf_proofs_dir = REPO_ROOT / "data" / "phase2a_cf" / "proofs"

    base_items: list[dict[str, object]] = []
    for path in sorted(base_pages.glob("aes_*.html")):
        group = "aescode_website" if path.stem.startswith("aes_web_") else "aescode_component"
        tokens = phase2a_mod._cliche_tokens(path.read_text(encoding="utf-8", errors="replace"))
        base_items.append(
            {
                "id": path.stem,
                "group": group,
                "parent_id": path.stem,
                "path": str(path),
                "proof_dir": str(base_proofs / path.stem),
                "cliche": phase2a_mod._is_cliche_label(tokens),
            }
        )
    for path in sorted(cal_dir.glob("*.html")):
        item_id = f"cal_{path.stem}"
        tokens = phase2a_mod._cliche_tokens(path.read_text(encoding="utf-8", errors="replace"))
        base_items.append(
            {
                "id": item_id,
                "group": "calibration_clean",
                "parent_id": item_id,
                "path": str(path),
                "proof_dir": str(base_proofs / item_id),
                "cliche": phase2a_mod._is_cliche_label(tokens),
            }
        )

    all_items = list(base_items)
    cf_specs: list[tuple[str, str, str]] = []
    for item in base_items:
        parent_id = str(item["id"])
        for cb_index in (0, 1):
            cb_id = f"p2_cb{cb_index}_{parent_id}"
            cb_path = cf_html_dir / f"{cb_id}.html"
            if cb_path.is_file():
                tokens = phase2a_mod._cliche_tokens(cb_path.read_text(encoding="utf-8", errors="replace"))
                all_items.append(
                    {
                        "id": cb_id,
                        "group": "cf_craft_break",
                        "parent_id": parent_id,
                        "path": str(cb_path),
                        "proof_dir": str(cf_proofs_dir / cb_id),
                        "cliche": phase2a_mod._is_cliche_label(tokens),
                    }
                )
                cf_specs.append(("craft_break", parent_id, cb_id))
        for ss_index in (0, 1):
            ss_id = f"p2_ss{ss_index}_{parent_id}"
            ss_path = cf_html_dir / f"{ss_id}.html"
            if ss_path.is_file():
                tokens = phase2a_mod._cliche_tokens(ss_path.read_text(encoding="utf-8", errors="replace"))
                all_items.append(
                    {
                        "id": ss_id,
                        "group": "cf_style_shift",
                        "parent_id": parent_id,
                        "path": str(ss_path),
                        "proof_dir": str(cf_proofs_dir / ss_id),
                        "cliche": phase2a_mod._is_cliche_label(tokens),
                    }
                )
                cf_specs.append(("style_shift", parent_id, ss_id))

    kept_records: list[dict[str, object]] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []
    for item in all_items:
        report_path = Path(str(item["proof_dir"])) / "loupe_report.json"
        png_path = Path(str(item["proof_dir"])) / "desktop-light.png"
        if not report_path.is_file() or not png_path.is_file():
            continue
        with Image.open(png_path) as opened_image:
            rgb_image = opened_image.convert("RGB").copy()
        if float(np.std(np.asarray(rgb_image, dtype=np.float32))) < 3.0:
            continue
        craft = compute_loupe_vdet(json.loads(report_path.read_text(encoding="utf-8")))
        kept_records.append({**item, **craft})
        palettes.append(extract_palette_moments(rgb_image))
        dom_stats.append(extract_html_structural_stats(Path(str(item["path"]))))

    sort_order = np.argsort([str(record["id"]) for record in kept_records])
    kept_records = [kept_records[int(index)] for index in sort_order]
    palettes_np = np.vstack([palettes[int(index)] for index in sort_order]).astype(np.float32)
    dom_stats_np = np.vstack([dom_stats[int(index)] for index in sort_order]).astype(np.float32)

    id_to_index = {str(record["id"]): index for index, record in enumerate(kept_records)}
    v_det_np = np.array([float(record["v_det"]) for record in kept_records], dtype=np.float32)
    valid_cb = [
        (id_to_index[parent], id_to_index[child])
        for kind, parent, child in cf_specs
        if kind == "craft_break"
        and parent in id_to_index
        and child in id_to_index
        and (v_det_np[id_to_index[parent]] - v_det_np[id_to_index[child]]) >= 0.15
    ]
    valid_ss = [
        (id_to_index[parent], id_to_index[child])
        for kind, parent, child in cf_specs
        if kind == "style_shift"
        and parent in id_to_index
        and child in id_to_index
        and abs(v_det_np[id_to_index[parent]] - v_det_np[id_to_index[child]]) <= 0.15
    ]

    cached = np.load(PHASE2A_CACHE)
    expected_key = f"v2:{len(kept_records)}:{len(valid_cb)}:{len(valid_ss)}"
    actual_key = str(cached["key"])
    if actual_key != expected_key:
        raise RuntimeError(f"Phase 2A cache key mismatch: expected {expected_key}, got {actual_key}")

    return {
        "records": kept_records,
        "dino_wire": cached["dino_wire"].astype(np.float32),
        "siglip_rgb": cached["siglip_rgb"].astype(np.float32),
        "palettes": palettes_np,
        "dom_stats": dom_stats_np,
        "v_det": v_det_np,
        "valid_cb": valid_cb,
        "valid_ss": valid_ss,
    }


def _encode_png_features(scorer: object, png_path: Path, html_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(png_path) as opened_image:
        rgb_image = opened_image.convert("RGB").copy()
    wire_image = make_wireframe_view(rgb_image)
    palette = extract_palette_moments(rgb_image)[None, :].astype(np.float32)
    dom_stat = (
        extract_html_structural_stats(html_path)[None, :].astype(np.float32)
        if html_path is not None and html_path.is_file()
        else np.zeros((1, 10), dtype=np.float32)
    )
    with torch.no_grad():
        dino_inputs = scorer._dino_processor(images=[wire_image], return_tensors="pt").to(scorer._device)
        dino_features = functional.normalize(
            scorer._dino_model(**dino_inputs).last_hidden_state[:, 0].float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            dim=1,
        ).cpu().numpy().astype(np.float32)
        siglip_inputs = scorer._siglip_processor(images=[rgb_image], return_tensors="pt").to(scorer._device)
        vision_out = scorer._siglip_model.get_image_features(**siglip_inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
        siglip_features = functional.normalize(
            vision_out.float(),
            p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            dim=1,
        ).cpu().numpy().astype(np.float32)
    phi_struct = _unit_concat(dino_features, dom_stat, weight=0.75)[0]
    phi_surf = _unit_concat(siglip_features, palette, weight=0.35)[0]
    return phi_struct, phi_surf


def _collect_ood_llm_renders(scorer: object) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    # Phase 3B p02 light-mode enterprise slop (both arms marked slop by human blind note).
    p3b_root = REPO_ROOT / "data" / "phase3b_blind_ab"
    for arm_name, label in (("craft_bon4", 1), ("planish_guided", 1)):
        png_path = p3b_root / "winner_proofs" / "p02_finance_ledger" / arm_name / "desktop-light.png"
        if png_path.is_file():
            phi_struct, phi_surf = _encode_png_features(scorer, png_path, None)
            items.append({"id": f"p3b_p02_{arm_name}", "y_slop": label, "phi_struct": phi_struct, "phi_surf": phi_surf})

    # Phase 4C held-out sites: high-slop Arm A (`ui_slop=1.0`) vs clean Arm B (`ui_slop=0.0`).
    p4c_scorecard_path = REPO_ROOT / "research" / "results" / "phase4c_dom_rebuild.json"
    if p4c_scorecard_path.is_file():
        p4c = json.loads(p4c_scorecard_path.read_text(encoding="utf-8"))
        for site_id in ("linear", "teenage_engineering", "rauno", "stripe"):
            for arm_name, label in (("helium_craft_bon4", 1), ("helium_planish_v4c", 0)):
                tag = str(p4c["per_site"][site_id][arm_name]["selected_tag"])
                if arm_name == "helium_craft_bon4":
                    html_path = REPO_ROOT / "data" / "phase4b_frontier_rebuild" / "pages" / site_id / f"neutral_{tag}.html"
                else:
                    html_path = REPO_ROOT / "data" / "phase4c_dom_rebuild" / "pages" / site_id / f"planish_{tag}.html"
                png_path = REPO_ROOT / "data" / "phase4c_dom_rebuild" / "winner_proofs" / site_id / arm_name / "desktop-light.png"
                if png_path.is_file() and html_path.is_file():
                    phi_struct, phi_surf = _encode_png_features(scorer, png_path, html_path)
                    items.append({"id": f"p4c_{site_id}_{arm_name}", "y_slop": label, "phi_struct": phi_struct, "phi_surf": phi_surf})
    return items


def _safe_auroc(labels: np.ndarray, probs: np.ndarray) -> float | None:
    if len(np.unique(labels.astype(int))) < 2:
        return None
    return round(float(roc_auc_score(labels.astype(int), probs)), 4)


def _evaluate_ensemble(
    ensemble: PlanishUIEnsemble,
    device: torch.device,
    phi_struct_full: np.ndarray,
    phi_struct_zero: np.ndarray,
    phi_surf_np: np.ndarray,
    v_det_np: np.ndarray,
    slop_labels: np.ndarray,
    groups: np.ndarray,
    test_indices: np.ndarray,
    cb_test: list[tuple[int, int]],
    ss_test: list[tuple[int, int]],
    m_canon_heldout: list[dict[str, object]],
    ood_items: list[dict[str, object]],
) -> dict[str, object]:
    ensemble.eval()
    with torch.no_grad():
        craft_full, _, taste_full, slop_full = ensemble.predict(
            torch.tensor(phi_struct_full, device=device),
            torch.tensor(phi_surf_np, device=device),
        )
        _, _, _, slop_zero = ensemble.predict(
            torch.tensor(phi_struct_zero, device=device),
            torch.tensor(phi_surf_np, device=device),
        )
    craft_np = craft_full.cpu().numpy()
    taste_np = taste_full.cpu().numpy()
    slop_full_np = slop_full.cpu().numpy()
    slop_zero_np = slop_zero.cpu().numpy()

    test_vdet = v_det_np[test_indices]
    craft_auroc = _safe_auroc((test_vdet >= 0.75).astype(int), craft_np[test_indices])
    cb_dists = [float(1.0 - np.dot(taste_np[parent], taste_np[child])) for parent, child in cb_test]
    ss_dists = [float(1.0 - np.dot(taste_np[parent], taste_np[child])) for parent, child in ss_test]
    disentangle = round(float(np.mean(ss_dists)) / max(float(np.mean(cb_dists)), 1e-6), 4) if cb_dists and ss_dists else None

    aes_mask = np.isin(groups[test_indices], ["aescode_website", "aescode_component"])
    all_mask = np.isin(groups[test_indices], ["aescode_website", "aescode_component", "calibration_clean"])

    m_canon_scores: dict[str, float] = {}
    false_positives = 0
    for item in m_canon_heldout:
        with torch.no_grad():
            _, _, _, slop_prob = ensemble.predict(
                torch.tensor(item["phi_struct"][None, :], device=device),
                torch.tensor(item["phi_surf"][None, :], device=device),
            )
        probability = float(slop_prob.item())
        m_canon_scores[str(item["id"])] = round(probability, 4)
        if probability > 0.50:
            false_positives += 1

    ood_probs = []
    ood_labels = []
    ood_detail: dict[str, float] = {}
    for item in ood_items:
        with torch.no_grad():
            _, _, _, slop_prob = ensemble.predict(
                torch.tensor(item["phi_struct"][None, :], device=device),
                torch.tensor(item["phi_surf"][None, :], device=device),
            )
        probability = float(slop_prob.item())
        ood_probs.append(probability)
        ood_labels.append(int(item["y_slop"]))
        ood_detail[str(item["id"])] = round(probability, 4)

    ood_labels_np = np.array(ood_labels, dtype=int)
    ood_probs_np = np.array(ood_probs, dtype=np.float32)

    return {
        "craft_auroc_ge_075": craft_auroc,
        "disentanglement_ratio": disentangle,
        "phase2a_within_aes_auroc_full_dom": _safe_auroc(slop_labels[test_indices][aes_mask], slop_full_np[test_indices][aes_mask]),
        "phase2a_within_aes_auroc_dom_zero": _safe_auroc(slop_labels[test_indices][aes_mask], slop_zero_np[test_indices][aes_mask]),
        "phase2a_all_auroc_full_dom": _safe_auroc(slop_labels[test_indices][all_mask], slop_full_np[test_indices][all_mask]),
        "phase2a_all_auroc_dom_zero": _safe_auroc(slop_labels[test_indices][all_mask], slop_zero_np[test_indices][all_mask]),
        "m_canon_heldout_scores": m_canon_scores,
        "m_canon_heldout_mean_slop": round(float(np.mean(list(m_canon_scores.values()))), 4),
        "m_canon_heldout_fp_gt_050": false_positives,
        "ood_slop_vs_clean_auroc": _safe_auroc(ood_labels_np, ood_probs_np),
        "ood_mean_slop_positive": round(float(np.mean(ood_probs_np[ood_labels_np == 1])), 4) if np.any(ood_labels_np == 1) else None,
        "ood_mean_slop_negative": round(float(np.mean(ood_probs_np[ood_labels_np == 0])), 4) if np.any(ood_labels_np == 0) else None,
        "ood_scores": ood_detail,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[phase5b] Device: {device}", flush=True)

    dataset = _load_phase2a_cached_dataset()
    records = dataset["records"]
    dino_wire = dataset["dino_wire"]
    siglip_rgb = dataset["siglip_rgb"]
    palettes = dataset["palettes"]
    dom_stats = dataset["dom_stats"]
    v_det_np = dataset["v_det"]
    valid_cb = dataset["valid_cb"]
    valid_ss = dataset["valid_ss"]

    phi_struct_full = _unit_concat(dino_wire, dom_stats, weight=0.75).astype(np.float32)
    phi_struct_zero = _unit_concat(dino_wire, np.zeros_like(dom_stats), weight=0.75).astype(np.float32)
    phi_surf_np = _unit_concat(siglip_rgb, palettes, weight=0.35).astype(np.float32)

    groups = np.array([str(record["group"]) for record in records])
    slop_labels = np.array([float(record["cliche"]) for record in records], dtype=np.float32)
    parent_ids = np.array([str(record["parent_id"]) for record in records])

    outer = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    train_indices, temp_indices = next(outer.split(phi_struct_full, v_det_np, groups=parent_ids))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(inner.split(phi_struct_full[temp_indices], v_det_np[temp_indices], groups=parent_ids[temp_indices]))
    test_indices = temp_indices[test_rel]
    test_set = set(test_indices.tolist())
    slop_train_indices = train_indices[np.isin(groups[train_indices], ["aescode_website", "aescode_component", "calibration_clean"])]
    cb_test = [(parent, child) for parent, child in valid_cb if parent in test_set and child in test_set]
    ss_test = [(parent, child) for parent, child in valid_ss if parent in test_set and child in test_set]

    scorer = get_ui_scorer()
    if not scorer.load():
        raise RuntimeError("PlanishUIScorer failed to load.")

    m_canon_train: list[dict[str, object]] = []
    m_canon_heldout: list[dict[str, object]] = []
    for site_entry in load_m_canon():
        site_id = str(site_entry["id"])
        png_path = M_CANON_PROOFS / site_id / "desktop-light.png"
        if not png_path.is_file():
            continue
        phi_struct, phi_surf = _encode_png_features(scorer, png_path, None)
        record = {"id": site_id, "y_slop": 0.0, "phi_struct": phi_struct, "phi_surf": phi_surf}
        if site_id in HELDOUT_M_CANON_IDS:
            m_canon_heldout.append(record)
        else:
            m_canon_train.append(record)

    ood_items = _collect_ood_llm_renders(scorer)
    print(
        f"[phase5b] Phase 2A matched cache ({len(records)} rows, slop_train={len(slop_train_indices)}) | "
        f"M_canon train={len(m_canon_train)} heldout={len(m_canon_heldout)} | OOD LLM={len(ood_items)}",
        flush=True,
    )

    ensemble_before, _ = load_ensemble_safetensors(ACTIVE_CHECKPOINT, device=device)
    metrics_before = _evaluate_ensemble(
        ensemble_before,
        device,
        phi_struct_full,
        phi_struct_zero,
        phi_surf_np,
        v_det_np,
        slop_labels,
        groups,
        test_indices,
        cb_test,
        ss_test,
        m_canon_heldout,
        ood_items,
    )

    # Retrain ONLY `slop_head` on a fresh copy while keeping all craft & taste weights frozen.
    ensemble_after, metadata = load_ensemble_safetensors(ACTIVE_CHECKPOINT, device=device)
    base_struct_full_t = torch.tensor(phi_struct_full[slop_train_indices], device=device)
    base_struct_zero_t = torch.tensor(phi_struct_zero[slop_train_indices], device=device)
    base_surf_t = torch.tensor(phi_surf_np[slop_train_indices], device=device)
    base_labels_t = torch.tensor(slop_labels[slop_train_indices], device=device)

    mc_struct_t = torch.tensor(np.vstack([item["phi_struct"] for item in m_canon_train] * M_CANON_UPSAMPLE), device=device)
    mc_surf_t = torch.tensor(np.vstack([item["phi_surf"] for item in m_canon_train] * M_CANON_UPSAMPLE), device=device)
    mc_labels_t = torch.zeros(mc_struct_t.shape[0], dtype=torch.float32, device=device)

    for member_index, member in enumerate(ensemble_after.members):
        torch.manual_seed(SEED + member_index * 17)
        for parameter in member.parameters():
            parameter.requires_grad = False
        for parameter in member.slop_head.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(member.slop_head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        member.train()
        for _epoch in range(TRAIN_EPOCHS):
            dropout_mask = (torch.rand(base_struct_full_t.shape[0], 1, device=device) < DOM_DROPOUT_PROB)
            mixed_struct = torch.where(dropout_mask, base_struct_zero_t, base_struct_full_t)
            batch_struct = torch.cat([mixed_struct, mc_struct_t], dim=0)
            batch_surf = torch.cat([base_surf_t, mc_surf_t], dim=0)
            batch_labels = torch.cat([base_labels_t, mc_labels_t], dim=0)
            optimizer.zero_grad()
            _, _, slop_prob, _ = member(batch_struct, batch_surf)
            loss = functional.binary_cross_entropy(torch.clamp(slop_prob, 1e-6, 1.0 - 1e-6), batch_labels)
            loss.backward()
            optimizer.step()

    save_ensemble_safetensors(
        ensemble_after,
        EXP_CHECKPOINT,
        metadata={**metadata, "phase": "phase5b_slop_url_retrain_exp"},
    )
    metrics_after = _evaluate_ensemble(
        ensemble_after,
        device,
        phi_struct_full,
        phi_struct_zero,
        phi_surf_np,
        v_det_np,
        slop_labels,
        groups,
        test_indices,
        cb_test,
        ss_test,
        m_canon_heldout,
        ood_items,
    )

    craft_drift = abs(float(metrics_after["craft_auroc_ge_075"]) - float(metrics_before["craft_auroc_ge_075"]))
    dis_drift = abs(float(metrics_after["disentanglement_ratio"]) - float(metrics_before["disentanglement_ratio"]))
    report = {
        "benchmark": "phase5b_slop_url_retrain",
        "device": str(device),
        "dom_dropout_prob": DOM_DROPOUT_PROB,
        "m_canon_train_count": len(m_canon_train),
        "m_canon_heldout_ids": sorted(HELDOUT_M_CANON_IDS),
        "m_canon_upsample": M_CANON_UPSAMPLE,
        "craft_auroc_drift": round(craft_drift, 6),
        "disentanglement_drift": round(dis_drift, 6),
        "before_active_v02": metrics_before,
        "after_phase5b_exp": metrics_after,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[phase5b] BEFORE vs AFTER:", flush=True)
    print(f"  Craft drift={craft_drift:.6f} | Disentanglement drift={dis_drift:.6f}", flush=True)
    print(
        f"  Phase 2A within_aes (full DOM): {metrics_before['phase2a_within_aes_auroc_full_dom']} -> {metrics_after['phase2a_within_aes_auroc_full_dom']} "
        f"| (dom=0): {metrics_before['phase2a_within_aes_auroc_dom_zero']} -> {metrics_after['phase2a_within_aes_auroc_dom_zero']}",
        flush=True,
    )
    print(
        f"  M_canon heldout (5 URL-only): mean_slop {metrics_before['m_canon_heldout_mean_slop']} -> {metrics_after['m_canon_heldout_mean_slop']} "
        f"| FP(>0.50): {metrics_before['m_canon_heldout_fp_gt_050']}/5 -> {metrics_after['m_canon_heldout_fp_gt_050']}/5",
        flush=True,
    )
    print(f"  M_canon heldout BEFORE: {metrics_before['m_canon_heldout_scores']}", flush=True)
    print(f"  M_canon heldout AFTER:  {metrics_after['m_canon_heldout_scores']}", flush=True)
    print(
        f"  OOD LLM slop vs clean AUROC: {metrics_before['ood_slop_vs_clean_auroc']} -> {metrics_after['ood_slop_vs_clean_auroc']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
