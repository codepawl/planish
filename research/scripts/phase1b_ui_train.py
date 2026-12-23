"""Phase 1B: Expanded AesCode-358K (n=120) + Counterfactuals + Factorized UI Head.

Trains and ablates a lightweight K=5 `PlanishUIEnsemble` on 100% Apache-2.0 / MIT data:
- 120 sequential real AesCode-358K pages (70 websites + 50 UI components)
- 12 clean calibration templates (`fixtures/calibration/*.html`)
- 36 programmatic counterfactual DOM clones (18 craft-break/style-keep + 18 style-shift/craft-keep)

Compares:
1. `ablation_no_orth_no_cf` (Craft BCE + Taste contrastive only)
2. `planish_full_orth_cf` (+ weight orthogonality + HSIC + causal counterfactual invariance)

Saves local permissive checkpoint to `data/artifacts/planish_ui_permissive.safetensors`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoImageProcessor, AutoModel

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.model import PlanishUIEnsemble, PlanishUIHead, linear_hsic, save_ensemble_safetensors
from planish.ui_features import (
    compute_loupe_vdet,
    extract_html_structural_stats,
    extract_palette_moments,
    fuse_dual_density,
    make_wireframe_view,
    quantile_knn_density,
)

SLICE_DIR = REPO_ROOT / "data" / "aescode_slice"
CAL_DIR = REPO_ROOT / "fixtures" / "calibration"
CACHE_EMBS = SLICE_DIR / "phase1b_dual_embs.npz"
CKPT_OUT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase1b_ui_train.json"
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


def _resolve_loupe() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "loupe")
    if candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
        return ["node", candidate]
    return [candidate]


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


def _inject_craft_break(html_text: str, variant: int) -> str:
    if variant % 2 == 0:
        patch = """<style>
          body, main, section, article, aside, div, p, h1, h2, h3, span, a, li { color: #d8d8d4 !important; background-color: #ebebea !important; }
        </style>"""
    else:
        patch = """<style>
          body { overflow-x: visible !important; }
          main, .container, section { min-width: 1750px !important; }
          h1, p, a, button { color: #cfd1d6 !important; background-color: #e6e7eb !important; }
        </style>"""
    if "</head>" in html_text:
        return html_text.replace("</head>", patch + "\n</head>", 1)
    return patch + html_text


def _inject_style_shift(html_text: str, variant: int) -> str:
    themes = [
        # (bg, fg, surface, accent, font, radius)
        ("#0f172a", "#f1f5f9", "#1e293b", "#38bdf8", "ui-monospace, monospace", "0px"),
        ("#fdf6ec", "#2b1d14", "#f3e3cf", "#9a3412", "Georgia, serif", "16px"),
        ("#eef2f1", "#132a24", "#d9e4e1", "#0f766e", "system-ui, sans-serif", "6px"),
    ]
    bg, fg, surface, accent, font_stack, radius = themes[variant % len(themes)]
    patch = f"""<style>
      body {{ background: {bg} !important; color: {fg} !important; font-family: {font_stack} !important; }}
      h1, h2, h3, p, span, li, td, th, blockquote {{ color: {fg} !important; font-family: {font_stack} !important; }}
      section, article, aside, .card, .cell, .row, .tile, .box, .sheet, .entry, .kpi, .panel, .hero {{
        background-color: {surface} !important;
        border-radius: {radius} !important;
      }}
      a.cta, a.btn, button {{
        background-color: {accent} !important;
        color: {bg} !important;
        border-radius: {radius} !important;
      }}
    </style>"""
    if "</head>" in html_text:
        return html_text.replace("</head>", patch + "\n</head>", 1)
    return patch + html_text


def _run_loupe(html_path: Path, proof_dir: Path, loupe_cmd: list[str]) -> tuple[dict[str, object] | None, Path | None, str | None]:
    desktop_png = proof_dir / "desktop-light.png"
    json_cache = proof_dir / "loupe_report.json"
    if desktop_png.exists() and json_cache.exists():
        return json.loads(json_cache.read_text(encoding="utf-8")), desktop_png, None

    proof_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *loupe_cmd,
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
        return None, None, f"empty_stdout: {completed.stderr[:140]}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, None, f"json_error: {error}"
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not desktop_png.exists():
        return payload, None, "missing_png"
    return payload, desktop_png, None


@torch.no_grad()
def _encode_dinov2(images: list[Image.Image], device: torch.device, batch_size: int = 32) -> np.ndarray:
    print(f"Encoding {len(images)} wireframe renders with {DINO_MODEL} on {device}...")
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device)
    model.eval()
    chunks = []
    for start in range(0, len(images), batch_size):
        inputs = processor(images=images[start : start + batch_size], return_tensors="pt").to(device)
        cls_emb = functional.normalize(model(**inputs).last_hidden_state[:, 0].float(), p=2, dim=1)
        chunks.append(cls_emb.cpu().numpy().astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(chunks)


@torch.no_grad()
def _encode_siglip(images: list[Image.Image], device: torch.device, batch_size: int = 32) -> np.ndarray:
    print(f"Encoding {len(images)} RGB renders with {SIGLIP_MODEL} on {device}...")
    processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL)
    model = AutoModel.from_pretrained(SIGLIP_MODEL).to(device)
    model.eval()
    chunks = []
    for start in range(0, len(images), batch_size):
        inputs = processor(images=images[start : start + batch_size], return_tensors="pt").to(device)
        vision_out = model.get_image_features(**inputs)
        if not isinstance(vision_out, torch.Tensor):
            vision_out = vision_out.pooler_output
        normed = functional.normalize(vision_out.float(), p=2, dim=1)
        chunks.append(normed.cpu().numpy().astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(chunks)


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, weight: float) -> np.ndarray:
    p_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    s_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([p_norm, weight * s_norm]).astype(np.float32)


def _train_single_head(
    phi_struct: torch.Tensor,
    phi_surf: torch.Tensor,
    v_det: torch.Tensor,
    train_idx: np.ndarray,
    cb_pairs: list[tuple[int, int]],
    ss_pairs: list[tuple[int, int]],
    device: torch.device,
    *,
    use_orth_cf: bool,
    seed: int,
    epochs: int = 220,
    lr: float = 2e-3,
) -> PlanishUIHead:
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = PlanishUIHead(
        struct_dim=phi_struct.shape[1],
        surf_dim=phi_surf.shape[1],
        hidden_dim=64,
        taste_dim=32,
        dropout=0.15,
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    tr_tensor = torch.tensor(train_idx, dtype=torch.long, device=device)

    for _ in range(epochs):
        head.train()
        optimizer.zero_grad()
        craft_pred, taste_pred, craft_latent = head(phi_struct[tr_tensor], phi_surf[tr_tensor])
        craft_target = v_det[tr_tensor]
        craft_loss = functional.binary_cross_entropy(torch.clamp(craft_pred, 1e-5, 1.0 - 1e-5), craft_target)

        # Spread taste representations across distinct pages (mild VICReg-style variance floor).
        taste_std = torch.sqrt(torch.var(taste_pred, dim=0) + 1e-6)
        spread_loss = torch.mean(torch.relu(0.12 - taste_std))

        # Push style-shift pairs apart in taste space (even in no-orth baseline so both learn taste).
        ss_sep = head.craft_proj.weight.new_tensor(0.0)
        ss_craft_inv = head.craft_proj.weight.new_tensor(0.0)
        if ss_pairs:
            src_idx = torch.tensor([pair[0] for pair in ss_pairs], dtype=torch.long, device=device)
            dst_idx = torch.tensor([pair[1] for pair in ss_pairs], dtype=torch.long, device=device)
            c_src, t_src, _ = head(phi_struct[src_idx], phi_surf[src_idx])
            c_dst, t_dst, _ = head(phi_struct[dst_idx], phi_surf[dst_idx])
            # Encourage cosine similarity <= 0.45 for distinct style themes.
            ss_sep = torch.mean(torch.relu(torch.sum(t_src * t_dst, dim=-1) - 0.45) ** 2)
            ss_craft_inv = torch.mean((c_src - c_dst) ** 2)

        cb_taste_inv = head.craft_proj.weight.new_tensor(0.0)
        if use_orth_cf and cb_pairs:
            src_idx = torch.tensor([pair[0] for pair in cb_pairs], dtype=torch.long, device=device)
            dst_idx = torch.tensor([pair[1] for pair in cb_pairs], dtype=torch.long, device=device)
            _, t_src, _ = head(phi_struct[src_idx], phi_surf[src_idx])
            _, t_dst, _ = head(phi_struct[dst_idx], phi_surf[dst_idx])
            cb_taste_inv = torch.mean(1.0 - torch.sum(t_src * t_dst, dim=-1))

        total_loss = craft_loss + 0.4 * spread_loss + 0.8 * ss_sep
        if use_orth_cf:
            orth_loss = head.weight_orthogonality_loss()
            hsic_loss = linear_hsic(craft_latent, taste_pred)
            total_loss = total_loss + 1.5 * cb_taste_inv + 1.5 * ss_craft_inv + 4.0 * orth_loss + 0.5 * hsic_loss

        total_loss.backward()
        optimizer.step()

    head.eval()
    return head


def _eval_ensemble(
    ensemble: PlanishUIEnsemble,
    phi_struct: torch.Tensor,
    phi_surf: torch.Tensor,
    v_det_np: np.ndarray,
    test_idx: np.ndarray,
    cb_test: list[tuple[int, int]],
    ss_test: list[tuple[int, int]],
    aes_mask: np.ndarray,
    cal_mask: np.ndarray,
) -> dict[str, object]:
    with torch.no_grad():
        mean_craft, std_craft, mean_taste = ensemble.predict(phi_struct, phi_surf)
    craft_np = mean_craft.cpu().numpy()
    std_np = std_craft.cpu().numpy()
    taste_np = mean_taste.cpu().numpy()

    mae = float(np.mean(np.abs(craft_np[test_idx] - v_det_np[test_idx])))
    binary_pass = (v_det_np[test_idx] >= 0.75).astype(int)
    auroc = float(roc_auc_score(binary_pass, craft_np[test_idx])) if len(np.unique(binary_pass)) > 1 else None

    def _pair_metrics(pairs: list[tuple[int, int]]) -> dict[str, float | int | None]:
        if not pairs:
            return {"n_pairs": 0, "mean_abs_craft_diff": None, "mean_taste_cos_dist": None}
        c_diffs = [abs(float(craft_np[a] - craft_np[b])) for a, b in pairs]
        t_dists = [1.0 - float(np.dot(taste_np[a], taste_np[b])) for a, b in pairs]
        return {
            "n_pairs": len(pairs),
            "mean_abs_craft_diff": float(np.mean(c_diffs)),
            "mean_taste_cos_dist": float(np.mean(t_dists)),
        }

    return {
        "test_craft_mae": mae,
        "test_craft_auroc_ge_075": auroc,
        "heldout_craft_break_pairs": _pair_metrics(cb_test),
        "heldout_style_shift_pairs": _pair_metrics(ss_test),
        "uncertainty_mean_aes": float(np.mean(std_np[aes_mask])),
        "uncertainty_mean_cal": float(np.mean(std_np[cal_mask])),
    }


def main() -> None:
    device = _get_device()
    loupe_cmd = _resolve_loupe()
    pages_dir = SLICE_DIR / "pages"
    cf_dir = SLICE_DIR / "counterfactuals"
    proofs_dir = SLICE_DIR / "proofs"
    pages_dir.mkdir(parents=True, exist_ok=True)
    cf_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sequential 70 real websites + 50 UI components from AesCode-358K.
    web_entries = _parse_json_prefix(SLICE_DIR / "general_website1_head.json", limit=70)
    comp_entries = _parse_json_prefix(SLICE_DIR / "ui_component_head.json", limit=50)
    print(f"Loaded {len(web_entries)} AesCode websites + {len(comp_entries)} UI components")

    manifest: list[dict[str, object]] = []
    for pos, entry in enumerate(web_entries):
        item_id = f"aes_web_{pos:02d}"
        path = pages_dir / f"{item_id}.html"
        if not path.exists():
            path.write_text(str(entry["html"]), encoding="utf-8")
        tokens = _cliche_tokens(path.read_text(encoding="utf-8", errors="replace"))
        manifest.append({"id": item_id, "group": "aescode_website", "parent_id": item_id, "path": str(path), "tokens": tokens, "cliche_count": int(sum(tokens.values()))})

    for pos, entry in enumerate(comp_entries):
        item_id = f"aes_comp_{pos:02d}"
        path = pages_dir / f"{item_id}.html"
        if not path.exists():
            path.write_text(str(entry["html"]), encoding="utf-8")
        tokens = _cliche_tokens(path.read_text(encoding="utf-8", errors="replace"))
        manifest.append({"id": item_id, "group": "aescode_component", "parent_id": item_id, "path": str(path), "tokens": tokens, "cliche_count": int(sum(tokens.values()))})

    # 2. All 12 loupe-clean calibration templates.
    cal_paths = sorted(CAL_DIR.glob("*.html"))
    for path in cal_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        tokens = _cliche_tokens(text)
        manifest.append({"id": f"cal_{path.stem}", "group": "calibration_clean", "parent_id": f"cal_{path.stem}", "path": str(path), "tokens": tokens, "cliche_count": int(sum(tokens.values()))})

    # 3. 36 programmatic counterfactual clones (18 craft-break + 18 style-shift).
    # Parent pool: 12 calibration templates + first 6 websites.
    cf_parents = manifest[-len(cal_paths) :] + manifest[:6]
    cf_specs: list[tuple[str, str, str]] = []
    for pos, parent in enumerate(cf_parents):
        parent_html = Path(str(parent["path"])).read_text(encoding="utf-8", errors="replace")
        cb_id = f"cf_cb_{parent['id']}"
        cb_path = cf_dir / f"{cb_id}.html"
        cb_path.write_text(_inject_craft_break(parent_html, pos), encoding="utf-8")
        cb_tokens = _cliche_tokens(cb_path.read_text(encoding="utf-8", errors="replace"))
        manifest.append({"id": cb_id, "group": "cf_craft_break", "parent_id": str(parent["id"]), "path": str(cb_path), "tokens": cb_tokens, "cliche_count": int(sum(cb_tokens.values()))})
        cf_specs.append(("craft_break", str(parent["id"]), cb_id))

        ss_id = f"cf_ss_{parent['id']}"
        ss_path = cf_dir / f"{ss_id}.html"
        ss_path.write_text(_inject_style_shift(parent_html, pos), encoding="utf-8")
        ss_tokens = _cliche_tokens(ss_path.read_text(encoding="utf-8", errors="replace"))
        manifest.append({"id": ss_id, "group": "cf_style_shift", "parent_id": str(parent["id"]), "path": str(ss_path), "tokens": ss_tokens, "cliche_count": int(sum(ss_tokens.values()))})
        cf_specs.append(("style_shift", str(parent["id"]), ss_id))

    # 4. Render & inspect with real loupe (cached per page).
    kept_records: list[dict[str, object]] = []
    errors = []
    blank_count = 0
    rgb_images: list[Image.Image] = []
    wire_images: list[Image.Image] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []

    for pos, item in enumerate(manifest):
        payload, png_path, err = _run_loupe(Path(str(item["path"])), proofs_dir / str(item["id"]), loupe_cmd)
        if err is not None or payload is None or png_path is None:
            errors.append({"id": item["id"], "group": item["group"], "error": err})
            continue
        with Image.open(png_path) as raw_img:
            rgb = raw_img.convert("RGB").copy()
        if float(np.std(np.asarray(rgb, dtype=np.float32))) < 3.0:
            blank_count += 1
            continue
        craft = compute_loupe_vdet(payload)
        kept_records.append({**item, **craft})
        rgb_images.append(rgb)
        wire_images.append(make_wireframe_view(rgb))
        palettes.append(extract_palette_moments(rgb))
        dom_stats.append(extract_html_structural_stats(Path(str(item["path"]))))
        if (pos + 1) % 25 == 0:
            print(f"  loupe rendered {pos + 1}/{len(manifest)}")

    print(f"Kept {len(kept_records)}/{len(manifest)} non-blank renders (errors={len(errors)}, blank={blank_count})")
    id_to_index = {str(rec["id"]): i for i, rec in enumerate(kept_records)}

    # 5. Cache or compute CUDA dual-view embeddings.
    cache_key = f"{len(kept_records)}"
    if CACHE_EMBS.exists():
        cached = np.load(CACHE_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loading cached dual-view embeddings from {CACHE_EMBS}")
            dino_wire = cached["dino_wire"]
            siglip_rgb = cached["siglip_rgb"]
        else:
            dino_wire = _encode_dinov2(wire_images, device)
            siglip_rgb = _encode_siglip(rgb_images, device)
            np.savez_compressed(CACHE_EMBS, key=cache_key, dino_wire=dino_wire, siglip_rgb=siglip_rgb)
    else:
        dino_wire = _encode_dinov2(wire_images, device)
        siglip_rgb = _encode_siglip(rgb_images, device)
        np.savez_compressed(CACHE_EMBS, key=cache_key, dino_wire=dino_wire, siglip_rgb=siglip_rgb)

    dom_mat = np.vstack(dom_stats)
    pal_mat = np.vstack(palettes)
    phi_struct_np = _unit_concat(dino_wire, dom_mat, weight=0.75)
    phi_surf_np = _unit_concat(siglip_rgb, pal_mat, weight=0.35)

    groups = np.array([str(rec["group"]) for rec in kept_records])
    v_det_np = np.array([float(rec["v_det"]) for rec in kept_records], dtype=np.float32)
    passed_np = np.array([bool(rec["passed"]) for rec in kept_records])
    aes_mask = np.isin(groups, ["aescode_website", "aescode_component"])
    cal_mask = groups == "calibration_clean"

    # Real AesCode-358K (n=120) token & loupe summary.
    aes_recs = [rec for rec in kept_records if rec["group"] in ("aescode_website", "aescode_component")]
    token_keys = list(aes_recs[0]["tokens"].keys())
    token_prev = {key: float(np.mean([1.0 if rec["tokens"][key] else 0.0 for rec in aes_recs])) for key in token_keys}

    # Dual-view slop audit: (a) AesCode vs clean calibration, (b) within AesCode only.
    eval_mask = aes_mask | cal_mask
    y_aes_eval = aes_mask[eval_mask].astype(int)
    rho_w_all = quantile_knn_density(phi_struct_np[eval_mask], k_neighbors=5)
    rho_s_all = quantile_knn_density(phi_surf_np[eval_mask], k_neighbors=5)
    aes_indices = np.where(aes_mask)[0]
    y_cliche_in = np.array(
        [1 if (bool(kept_records[i]["tokens"]["gradient"]) and (bool(kept_records[i]["tokens"]["grid_3col"]) or bool(kept_records[i]["tokens"]["rounded_card"]))) else 0 for i in aes_indices],
        dtype=int,
    )
    rho_in_w = quantile_knn_density(phi_struct_np[aes_indices], k_neighbors=5)
    rho_in_s = quantile_knn_density(phi_surf_np[aes_indices], k_neighbors=5)
    fusion_audit = {}
    for label, mode, w_struct in [("max", "max", 0.5), ("weighted_0.65", "weighted", 0.65), ("weighted_0.80", "weighted", 0.80), ("geometric_0.65", "geometric", 0.65)]:
        fused_all = fuse_dual_density(rho_w_all, rho_s_all, mode=mode, weight_struct=w_struct)
        fused_in = fuse_dual_density(rho_in_w, rho_in_s, mode=mode, weight_struct=w_struct)
        fusion_audit[label] = {
            "aes_vs_clean_auroc": float(roc_auc_score(y_aes_eval, fused_all)),
            "within_aes_auroc": float(roc_auc_score(y_cliche_in, fused_in)) if len(np.unique(y_cliche_in)) > 1 else None,
        }

    # 6. Strict parent-grouped split so zero counterfactual clones leak across train/test.
    parent_ids = np.array([str(rec["parent_id"]) for rec in kept_records])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(splitter.split(phi_struct_np, v_det_np, groups=parent_ids))
    train_set = set(int(i) for i in train_idx)
    test_set = set(int(i) for i in test_idx)

    cb_train, cb_test, ss_train, ss_test = [], [], [], []
    for kind, p_id, child_id in cf_specs:
        if p_id not in id_to_index or child_id not in id_to_index:
            continue
        src, dst = id_to_index[p_id], id_to_index[child_id]
        # Verify real counterfactual validity using loupe V_det.
        if kind == "craft_break" and abs(v_det_np[src] - v_det_np[dst]) < 0.10:
            continue
        if kind == "style_shift" and abs(v_det_np[src] - v_det_np[dst]) > 0.20:
            continue
        if src in train_set and dst in train_set:
            (cb_train if kind == "craft_break" else ss_train).append((src, dst))
        elif src in test_set and dst in test_set:
            (cb_test if kind == "craft_break" else ss_test).append((src, dst))

    print(f"Split: train={len(train_idx)} test={len(test_idx)} | valid CF train=(cb:{len(cb_train)}, ss:{len(ss_train)}) test=(cb:{len(cb_test)}, ss:{len(ss_test)})")

    phi_struct_t = torch.tensor(phi_struct_np, dtype=torch.float32, device=device)
    phi_surf_t = torch.tensor(phi_surf_np, dtype=torch.float32, device=device)
    v_det_t = torch.tensor(v_det_np, dtype=torch.float32, device=device)

    # Train 5-member ensemble for BOTH ablation and full model.
    ens_ablation = PlanishUIEnsemble(phi_struct_np.shape[1], phi_surf_np.shape[1], n_members=5, hidden_dim=64, taste_dim=32).to(device)
    ens_full = PlanishUIEnsemble(phi_struct_np.shape[1], phi_surf_np.shape[1], n_members=5, hidden_dim=64, taste_dim=32).to(device)
    for member_idx in range(5):
        ens_ablation.members[member_idx] = _train_single_head(phi_struct_t, phi_surf_t, v_det_t, train_idx, cb_train, ss_train, device, use_orth_cf=False, seed=SEED + member_idx)
        ens_full.members[member_idx] = _train_single_head(phi_struct_t, phi_surf_t, v_det_t, train_idx, cb_train, ss_train, device, use_orth_cf=True, seed=SEED + member_idx)

    res_ablation = _eval_ensemble(ens_ablation, phi_struct_t, phi_surf_t, v_det_np, test_idx, cb_test, ss_test, aes_mask, cal_mask)
    res_full = _eval_ensemble(ens_full, phi_struct_t, phi_surf_t, v_det_np, test_idx, cb_test, ss_test, aes_mask, cal_mask)

    ckpt_meta = {
        "license": "Apache-2.0 / MIT compatible",
        "training_data": "AesCode-358K (n=120 prefix) + planish calibration (n=12) + DOM counterfactuals",
        "struct_backbone": DINO_MODEL,
        "surf_backbone": SIGLIP_MODEL,
        "test_craft_mae": res_full["test_craft_mae"],
        "test_craft_auroc": res_full["test_craft_auroc_ge_075"],
    }
    save_ensemble_safetensors(ens_full, CKPT_OUT, metadata=ckpt_meta)
    print(f"Saved local permissive checkpoint: {CKPT_OUT} ({CKPT_OUT.stat().st_size} bytes)")

    output = {
        "dataset": "AesCode-358K (n=120 sequential prefix) + planish calibration (n=12) + counterfactuals",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_attempted": len(manifest),
        "n_rendered_non_blank": len(kept_records),
        "n_errors": len(errors),
        "n_blank": blank_count,
        "aescode_summary": {
            "n_rendered": len(aes_recs),
            "loupe_pass_rate": float(np.mean(passed_np[aes_mask])),
            "v_det_mean": float(np.mean(v_det_np[aes_mask])),
            "token_prevalence": token_prev,
            "n_cliche": int(np.sum(y_cliche_in == 1)),
            "n_non_cliche": int(np.sum(y_cliche_in == 0)),
        },
        "dual_view_fusion_audit": fusion_audit,
        "split": {
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "cf_train_cb": len(cb_train),
            "cf_train_ss": len(ss_train),
            "cf_test_cb": len(cb_test),
            "cf_test_ss": len(ss_test),
        },
        "ensemble_ablation_no_orth_no_cf": res_ablation,
        "ensemble_planish_full_orth_cf": res_full,
        "local_checkpoint": {
            "path": "data/artifacts/planish_ui_permissive.safetensors",
            "bytes": int(CKPT_OUT.stat().st_size),
            "hf_uploaded": False,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Phase 1B Summary ===")
    print("AesCode loupe pass rate:", output["aescode_summary"]["loupe_pass_rate"], "cliche/non-cliche:", output["aescode_summary"]["n_cliche"], "/", output["aescode_summary"]["n_non_cliche"])
    print("Dual-view fusion:", json.dumps(fusion_audit, indent=2))
    print("Ablation (no orth/CF):", json.dumps(res_ablation, indent=2))
    print("Planish FULL (orth+CF):", json.dumps(res_full, indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
