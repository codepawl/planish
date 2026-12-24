"""Phase 8: SigLIP-SO400M-384 (1152-d) backbone experiment, scaled WebDev Arena v2, and E2E latency.

Keeps Phase 2A/2C/2D/2E artifacts untouched and saves experimental checkpoints under
`data/artifacts/*_so400m_exp.safetensors`. Evaluates head-to-head against:
- `planish v0.5` (`DINOv2-Small` + `SigLIP-Base-224`)
- `SigLIP-Base-224` (`768-d`)
- `SigLIP-SO400M-384` (`1152-d`)
- `PickScore v1` (`CLIP-ViT-H/14`, zero-shot + probe)
- `LAION Aesthetic v2` (`CLIP-ViT-L/14`, zero-shot + probe)

Splits:
- `purvanshi/TASTE` strict image-disjoint test (`6,570` pairs, `5,400` contested, `0%` leak)
- `lmarena-ai/arena-webdev-preferences` v1 (`test=89`, `craft_matched=34`)
- `lmarena-ai/arena-webdev-preferences` v2 scaled (`built_manifest_v2.json`, target `test>=300`)
- `AesCode-358K` / Phase 2A v2 held-out slop + counterfactual disentanglement
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(6)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2a_ui_scale_cf as phase2a_mod
import phase2c_pluralistic_taste as phase2c
import phase2d_frozen_basis_residual as phase2d
from planish.inference import PlanishUIScorer
from planish.model import (
    PlanishUIEnsemble,
    load_ensemble_safetensors,
    save_ensemble_safetensors,
)
from planish.ui_features import (
    extract_html_structural_stats,
    extract_palette_moments,
    make_wireframe_view,
)

RIVAL_CACHE_DIR = Path(
    os.environ.get("PLANISH_RIVAL_CACHE_DIR", str(REPO_ROOT / "data" / "phase8_so400m" / "cache"))
)
SO400M_MODEL = "google/siglip-so400m-patch14-384"
BASE_SIGLIP_MODEL = "google/siglip-base-patch16-224"
DINO_MODEL = "facebook/dinov2-small"

ACTIVE_PERM_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
ACTIVE_HUMAN_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_human_taste.safetensors"
EXP_PERM_SO400M_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive_so400m_exp.safetensors"
EXP_HUMAN_SO400M_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_human_taste_so400m_exp.safetensors"

WEBDEV_V2_MANIFEST = REPO_ROOT / "data" / "webdev_arena" / "built_manifest_v2.json"
WEBDEV_V2_PLANISH_CACHE = REPO_ROOT / "data" / "webdev_arena" / "webdev_v2_dual_so400m.npz"
WEBDEV_V2_RIVALS_CACHE = RIVAL_CACHE_DIR / "webdev_v2_rivals.npz"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase8_siglip_so400m_backbone.json"

SEED = phase2c.SEED
NUM_MEMBERS = phase2c.NUM_MEMBERS


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _wilson_ci(successes: int, total: int, z_score: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    ratio = successes / float(total)
    denom = 1.0 + (z_score * z_score) / total
    center = (ratio + (z_score * z_score) / (2.0 * total)) / denom
    margin = (z_score / denom) * math.sqrt(
        (ratio * (1.0 - ratio) / total) + (z_score * z_score) / (4.0 * total * total)
    )
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _load_rgb(image_path: Path) -> Image.Image:
    with Image.open(image_path) as raw_image:
        return raw_image.convert("RGB").copy()


def _measure_ms(runner_fn, warmup: int = 10, runs: int = 50) -> float:
    for _ in range(warmup):
        runner_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        runner_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return round(1000.0 * (time.perf_counter() - start) / float(runs), 3)


def _eval_scalar_webdev(
    scores: np.ndarray,
    winners: np.ndarray,
    craft_matched: np.ndarray,
    test_pairs: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    correct = np.array(
        [
            (float(scores[2 * int(pos)]) > float(scores[2 * int(pos) + 1]))
            if winners[pos] == 1
            else (float(scores[2 * int(pos) + 1]) > float(scores[2 * int(pos)]))
            for pos in test_pairs
        ],
        dtype=bool,
    )
    cm_mask = craft_matched[test_pairs]
    hits = int(np.sum(correct))
    cm_hits = int(np.sum(correct[cm_mask]))
    return {
        "acc_all": round(float(np.mean(correct)), 4),
        "ci95_all": _wilson_ci(hits, len(correct)),
        "acc_craft_matched": round(float(np.mean(correct[cm_mask])), 4) if np.any(cm_mask) else None,
        "ci95_craft_matched": _wilson_ci(cm_hits, int(np.sum(cm_mask))) if np.any(cm_mask) else None,
        "n_eval": int(len(test_pairs)),
        "n_craft_matched": int(np.sum(cm_mask)),
    }, correct


def _eval_slop_linear_probe(embeddings: np.ndarray, phase2a_state: dict[str, object]) -> dict[str, object]:
    slop_labels = phase2a_state["slop_labels"]
    slop_train_idx = phase2a_state["slop_train_idx"]
    groups = phase2a_state["groups"]
    test_idx = phase2a_state["test_idx"]
    clean_eval = test_idx[np.isin(groups[test_idx], ["aescode_website", "aescode_component", "calibration_clean"])]
    aes_eval = test_idx[np.isin(groups[test_idx], ["aescode_website", "aescode_component"])]
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)  # house-lint-disable-line code/no-abbreviated-name -- sklearn keyword
    classifier.fit(embeddings[slop_train_idx], slop_labels[slop_train_idx].astype(int))
    probs = classifier.predict_proba(embeddings)[:, 1]
    return {
        "slop_auroc_aes_vs_clean": round(float(roc_auc_score(slop_labels[clean_eval].astype(int), probs[clean_eval])), 4),
        "slop_auroc_within_aes": round(float(roc_auc_score(slop_labels[aes_eval].astype(int), probs[aes_eval])), 4),
        "n_test": int(len(clean_eval)),
        "n_within_aes": int(len(aes_eval)),
    }


def _eval_slop_scalar(scores: np.ndarray, phase2a_state: dict[str, object]) -> dict[str, object]:
    slop_labels = phase2a_state["slop_labels"]
    groups = phase2a_state["groups"]
    test_idx = phase2a_state["test_idx"]
    clean_eval = test_idx[np.isin(groups[test_idx], ["aescode_website", "aescode_component", "calibration_clean"])]
    aes_eval = test_idx[np.isin(groups[test_idx], ["aescode_website", "aescode_component"])]
    neg_scores = -np.asarray(scores, dtype=np.float64)
    return {
        "slop_auroc_aes_vs_clean": round(float(roc_auc_score(slop_labels[clean_eval].astype(int), neg_scores[clean_eval])), 4),
        "slop_auroc_within_aes": round(float(roc_auc_score(slop_labels[aes_eval].astype(int), neg_scores[aes_eval])), 4),
        "n_test": int(len(clean_eval)),
        "n_within_aes": int(len(aes_eval)),
    }


@torch.no_grad()
def _encode_image_backbone(
    model_id: str,
    image_paths: list[Path],
    device: torch.device,
    *,
    wireframe: bool = False,
    batch_size: int = 24,
    use_dino: bool = False,
    use_fp16: bool = True,
) -> np.ndarray:
    _clear_cuda()
    print(f"Encoding {len(image_paths)} images with {model_id} (wireframe={wireframe}, fp16={use_fp16})...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    chunks: list[np.ndarray] = []
    for start in range(0, len(image_paths), batch_size):
        images = [_load_rgb(path) for path in image_paths[start : start + batch_size]]
        if wireframe:
            images = [make_wireframe_view(image) for image in images]
        inputs = processor(images=images, return_tensors="pt").to(device)
        if dtype == torch.float16 and "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
        if use_dino:
            raw_feat = model(**inputs).last_hidden_state[:, 0].float()
        else:
            vision_out = model.get_image_features(**inputs)
            if not isinstance(vision_out, torch.Tensor):
                vision_out = vision_out.pooler_output
            raw_feat = vision_out.float()
        normed = torch.nn.functional.normalize(raw_feat, p=2, dim=-1)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
        chunks.append(normed.cpu().numpy().astype(np.float32))
    del model
    _clear_cuda()
    return np.vstack(chunks)


@torch.no_grad()
def _encode_laion_and_pickscore_webdev(
    image_paths: list[Path],
    cache_key: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    if WEBDEV_V2_RIVALS_CACHE.is_file():
        cached = np.load(WEBDEV_V2_RIVALS_CACHE)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached WebDev v2 rival features ({len(image_paths)} images)")
            return {name: cached[name] for name in cached.files if name != "key"}

    # 1. LAION Aesthetic v2 (CLIP-ViT-L/14 + linear MLP).
    _clear_cuda()
    print(f"[WebDev v2] Encoding {len(image_paths)} images with LAION Aesthetic v2...")
    laion_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    laion_clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to(device)
    laion_clip.eval()
    mlp_path = hf_hub_download(
        repo_id="shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE",
        filename="pytorch_model.bin",
    )
    mlp = torch.nn.Sequential(
        torch.nn.Linear(768, 1024),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(1024, 128),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(128, 64),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(64, 16),
        torch.nn.Linear(16, 1),
    )
    state = torch.load(mlp_path, map_location="cpu", weights_only=True)
    cleaned_state = {
        key.replace("mlp.layers.", "").replace("layers.", ""): value
        for key, value in state.items()
        if not key.startswith("vision_model.") and not key.startswith("visual_projection.")
    }
    mlp.load_state_dict(cleaned_state)
    mlp = mlp.to(device=device, dtype=torch.float32).eval()

    laion_embs_list: list[np.ndarray] = []
    laion_scores_list: list[np.ndarray] = []
    for start in range(0, len(image_paths), 32):
        imgs = [_load_rgb(path) for path in image_paths[start : start + 32]]
        inputs = laion_processor(images=imgs, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
        vision_out = laion_clip.vision_model(pixel_values=inputs["pixel_values"])
        feats = torch.nn.functional.normalize(laion_clip.visual_projection(vision_out.pooler_output).float(), dim=-1)
        scores = mlp(feats).squeeze(-1)
        laion_embs_list.append(feats.cpu().numpy().astype(np.float32))
        laion_scores_list.append(scores.cpu().numpy().astype(np.float32))
    laion_embs = np.vstack(laion_embs_list)
    laion_scores = np.concatenate(laion_scores_list)
    del laion_clip, mlp
    _clear_cuda()

    # 2. PickScore v1 (CLIP-ViT-H/14).
    print(f"[WebDev v2] Encoding {len(image_paths)} images with PickScore v1...")
    pick_processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1", torch_dtype=torch.float16).to(device).eval()
    logit_scale = float(pick_model.logit_scale.exp().item())
    pick_embs_list: list[np.ndarray] = []
    for start in range(0, len(image_paths), 24):
        imgs = [_load_rgb(path) for path in image_paths[start : start + 24]]
        inputs = pick_processor(images=imgs, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
        feats = pick_model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        pick_embs_list.append(feats.cpu().numpy().astype(np.float32))
    pick_embs = np.vstack(pick_embs_list)
    text_inputs = pick_processor(
        text=["a clean, well-designed website user interface"],
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)
    text_feat = pick_model.get_text_features(**text_inputs)
    if not isinstance(text_feat, torch.Tensor):
        text_feat = text_feat.pooler_output
    text_feat = torch.nn.functional.normalize(text_feat.float(), dim=-1).cpu().numpy().astype(np.float32)[0]
    pick_scores = (pick_embs @ text_feat) * logit_scale
    del pick_model
    _clear_cuda()

    WEBDEV_V2_RIVALS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        WEBDEV_V2_RIVALS_CACHE,
        key=cache_key,
        laion_embs=laion_embs,
        laion_scores=laion_scores,
        pick_embs=pick_embs,
        pick_scores=pick_scores,
    )
    return {
        "laion_embs": laion_embs,
        "laion_scores": laion_scores,
        "pick_embs": pick_embs,
        "pick_scores": pick_scores,
    }


def _load_webdev_v2_data(device: torch.device) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    manifest = json.loads(WEBDEV_V2_MANIFEST.read_text(encoding="utf-8"))
    pairs = list(manifest["pairs"])
    png_paths: list[Path] = []
    html_paths: list[Path] = []
    for pair in pairs:
        png_paths.append(Path(str(pair["a"]["png_path"])))
        html_paths.append(Path(str(pair["html_a"])))
        png_paths.append(Path(str(pair["b"]["png_path"])))
        html_paths.append(Path(str(pair["html_b"])))

    cache_key = f"webdev_v2:{len(pairs)}:{pairs[0]['id']}:{pairs[-1]['id']}"
    use_cache = False
    if WEBDEV_V2_PLANISH_CACHE.is_file():
        cached = np.load(WEBDEV_V2_PLANISH_CACHE)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loaded cached WebDev v2 dual+SO400M features ({len(pairs)} pairs)")
            dino_wire = cached["dino_wire"]
            siglip_base_rgb = cached["siglip_base_rgb"]
            siglip_so400m_rgb = cached["siglip_so400m_rgb"]
            dom_stats = cached["dom_stats"]
            palettes = cached["palettes"]
            use_cache = True
    if not use_cache:
        print(f"[WebDev v2] Extracting DOM stats & palette moments for {len(png_paths)} pages...")
        dom_stats = np.vstack([extract_html_structural_stats(path) if path.is_file() else np.zeros(10, dtype=np.float32) for path in html_paths])
        palettes = np.vstack([extract_palette_moments(_load_rgb(path)) for path in png_paths])
        dino_wire = _encode_image_backbone(DINO_MODEL, png_paths, device, wireframe=True, batch_size=32, use_dino=True, use_fp16=True)
        siglip_base_rgb = _encode_image_backbone(BASE_SIGLIP_MODEL, png_paths, device, wireframe=False, batch_size=32, use_dino=False, use_fp16=True)
        siglip_so400m_rgb = _encode_image_backbone(SO400M_MODEL, png_paths, device, wireframe=False, batch_size=16, use_dino=False, use_fp16=True)
        np.savez_compressed(
            WEBDEV_V2_PLANISH_CACHE,
            key=cache_key,
            dino_wire=dino_wire,
            siglip_base_rgb=siglip_base_rgb,
            siglip_so400m_rgb=siglip_so400m_rgb,
            dom_stats=dom_stats,
            palettes=palettes,
        )

    rivals = _encode_laion_and_pickscore_webdev(png_paths, cache_key, device)

    phi_struct = phase2c._unit_concat(dino_wire, dom_stats, weight=0.75)
    phi_surf_base = phase2c._unit_concat(siglip_base_rgb, palettes, weight=0.35)
    phi_surf_so400m = phase2c._unit_concat(siglip_so400m_rgb, palettes, weight=0.35)

    winners = np.array([1 if pair["winner"] == "model_a" else 0 for pair in pairs], dtype=np.int64)
    v_det_a = np.array([float(pair["a"]["v_det"]) for pair in pairs], dtype=np.float32)
    v_det_b = np.array([float(pair["b"]["v_det"]) for pair in pairs], dtype=np.float32)
    craft_matched = np.array([bool(pair["craft_matched"]) for pair in pairs], dtype=bool)
    sessions = np.array([str(pair["session_id"]) for pair in pairs])

    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_pairs, test_pairs = next(outer.split(winners, winners, groups=sessions))

    data = {
        "n_pairs": len(pairs),
        "phi_struct": phi_struct,
        "phi_surf_base": phi_surf_base,
        "phi_surf_so400m": phi_surf_so400m,
        "siglip_base_rgb": siglip_base_rgb,
        "siglip_so400m_rgb": siglip_so400m_rgb,
        "winners": winners,
        "v_det_a": v_det_a,
        "v_det_b": v_det_b,
        "craft_matched": craft_matched,
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
    }
    return data, rivals


def _train_permissive_so400m(phase2a_so400m: dict[str, object], device: torch.device) -> tuple[PlanishUIEnsemble, dict[str, object]]:
    """Train K=5 permissive head on SigLIP-SO400M using the exact Phase 2A v2 recipe."""
    phi_struct_t = torch.tensor(phase2a_so400m["phi_struct"], dtype=torch.float32, device=device)
    phi_surf_t = torch.tensor(phase2a_so400m["phi_surf"], dtype=torch.float32, device=device)
    v_det_t = torch.tensor(phase2a_so400m["v_det"], dtype=torch.float32, device=device)
    slop_t = torch.tensor(phase2a_so400m["slop_labels"], dtype=torch.float32, device=device)
    train_idx = phase2a_so400m["train_idx"]
    slop_train_idx = phase2a_so400m["slop_train_idx"]
    cb_train = phase2a_so400m["craft_break_train"]
    ss_train = phase2a_so400m["style_shift_train"]

    members = []
    subset_size = max(1, int(round(0.92 * len(train_idx))))
    for member_index in range(NUM_MEMBERS):
        rng_member = np.random.default_rng(SEED + member_index)
        bagged_train = rng_member.choice(train_idx, size=subset_size, replace=False)
        head = phase2a_mod._train_single_head(
            phi_struct_t,
            phi_surf_t,
            v_det_t,
            slop_t,
            bagged_train,
            slop_train_idx,
            cb_train,
            ss_train,
            device,
            lam_orth=0.0,
            lam_hsic=0.0,
            lam_cb_inv=1.0,
            lam_ss_craft=2.0,
            lam_ss_sep=1.5,
            seed=SEED + member_index,
            epochs=240,
            lr=2e-3,
        )
        members.append(head)

    ensemble = PlanishUIEnsemble(
        struct_dim=int(phase2a_so400m["phi_struct"].shape[1]),
        surf_dim=int(phase2a_so400m["phi_surf"].shape[1]),
        n_members=NUM_MEMBERS,
        hidden_dim=64,
        taste_dim=32,
        dropout=0.15,
    ).to(device)
    for member_index, head in enumerate(members):
        ensemble.members[member_index].load_state_dict(head.state_dict())
    ensemble.eval()

    test_metrics = phase2c._evaluate_phase2a_metrics(ensemble, phase2a_so400m, device, split="test")
    save_ensemble_safetensors(
        ensemble,
        EXP_PERM_SO400M_CKPT,
        metadata={
            "license": "Apache-2.0 / MIT / CC-BY-4.0 compatible",
            "phase": "8_siglip_so400m_permissive_exp",
            "struct_backbone": DINO_MODEL,
            "surf_backbone": SO400M_MODEL,
            "p2a_craft_auroc": test_metrics["craft_auroc_ge_075"],
            "p2a_disentanglement_ratio": test_metrics["disentanglement_ratio"],
        },
    )
    return ensemble, phase2c._strip_private(test_metrics)


def _benchmark_latency_and_vram(device: torch.device) -> dict[str, object]:
    """Measure head-only vs full end-to-end latency and peak VRAM on RTX 3060."""
    sample_png = sorted((REPO_ROOT / "data" / "aescode_slice" / "proofs").glob("cal_*/desktop-light.png"))[0]
    cal_name = sample_png.parent.name[4:]
    sample_html = REPO_ROOT / "fixtures" / "calibration" / f"{cal_name}.html"
    rgb_img = _load_rgb(sample_png)

    # 1. CPU feature extraction + preprocessing overhead.
    def cpu_features() -> None:
        wire_img = make_wireframe_view(rgb_img)
        _ = extract_palette_moments(rgb_img)
        _ = extract_html_structural_stats(sample_html)
        _ = wire_img

    cpu_feats_ms = _measure_ms(cpu_features, warmup=5, runs=30)

    # 2. Default planish v0.5 (DINOv2-Small + SigLIP-Base-224 + both heads).
    _clear_cuda()
    base_perm, _ = load_ensemble_safetensors(ACTIVE_PERM_CKPT, device=str(device))
    base_human, _ = load_ensemble_safetensors(ACTIVE_HUMAN_CKPT, device=str(device))
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    dino_model_f32 = AutoModel.from_pretrained(DINO_MODEL, torch_dtype=torch.float32).to(device).eval()
    sig_base_proc = AutoImageProcessor.from_pretrained(BASE_SIGLIP_MODEL)
    sig_base_f32 = AutoModel.from_pretrained(BASE_SIGLIP_MODEL, torch_dtype=torch.float32).to(device).eval()

    wire_img = make_wireframe_view(rgb_img)
    dino_inputs_f32 = dino_proc(images=[wire_img], return_tensors="pt").to(device)
    sig_base_inputs_f32 = sig_base_proc(images=[rgb_img], return_tensors="pt").to(device)
    batch_struct = torch.randn(64, 394, dtype=torch.float32, device=device)
    batch_surf_base = torch.randn(64, 780, dtype=torch.float32, device=device)
    one_struct = batch_struct[:1]
    one_surf_base = batch_surf_base[:1]
    one_struct_np = one_struct.cpu().numpy()
    one_surf_base_np = one_surf_base.cpu().numpy()

    def base_head_batched() -> None:
        _ = base_perm.predict(batch_struct, batch_surf_base)

    with torch.no_grad():
        base_head_b64_ms = round(_measure_ms(base_head_batched, warmup=20, runs=100) / 64.0, 4)
        base_head_single_prealloc_ms = _measure_ms(lambda: base_human.predict(one_struct, one_surf_base), warmup=20, runs=100)
        base_head_single_eager_ms = _measure_ms(
            lambda: base_human.predict(
                torch.tensor(one_struct_np, dtype=torch.float32, device=device),
                torch.tensor(one_surf_base_np, dtype=torch.float32, device=device),
            ),
            warmup=20,
            runs=100,
        )

    with torch.no_grad():
        dino_f32_ms = _measure_ms(lambda: dino_model_f32(**dino_inputs_f32).last_hidden_state[:, 0])
        sig_base_f32_ms = _measure_ms(lambda: sig_base_f32.get_image_features(**sig_base_inputs_f32))

        def base_e2e_f32() -> None:
            d_feat = dino_model_f32(**dino_inputs_f32).last_hidden_state[:, 0].float()
            s_out = sig_base_f32.get_image_features(**sig_base_inputs_f32)
            if not isinstance(s_out, torch.Tensor):
                s_out = s_out.pooler_output
            _ = d_feat.shape
            _ = s_out.shape
            _ = base_perm.predict(one_struct, one_surf_base)
            _ = base_human.predict(one_struct, one_surf_base)

        base_e2e_gpu_f32_ms = _measure_ms(base_e2e_f32)
        base_vram_f32_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

    del dino_model_f32, sig_base_f32
    _clear_cuda()

    # FP16 default backbones + actual PlanishUIScorer.score_image() wall clock.
    dino_model_f16 = AutoModel.from_pretrained(DINO_MODEL, torch_dtype=torch.float16).to(device).eval()
    sig_base_f16 = AutoModel.from_pretrained(BASE_SIGLIP_MODEL, torch_dtype=torch.float16).to(device).eval()
    dino_inputs_f16 = {key: value.to(dtype=torch.float16) if key == "pixel_values" else value for key, value in dino_inputs_f32.items()}
    sig_base_inputs_f16 = {key: value.to(dtype=torch.float16) if key == "pixel_values" else value for key, value in sig_base_inputs_f32.items()}

    with torch.no_grad():
        dino_f16_ms = _measure_ms(lambda: dino_model_f16(**dino_inputs_f16).last_hidden_state[:, 0])
        sig_base_f16_ms = _measure_ms(lambda: sig_base_f16.get_image_features(**sig_base_inputs_f16))

        def base_e2e_f16() -> None:
            _ = dino_model_f16(**dino_inputs_f16).last_hidden_state[:, 0].float()
            s_out = sig_base_f16.get_image_features(**sig_base_inputs_f16)
            if not isinstance(s_out, torch.Tensor):
                s_out = s_out.pooler_output
            _ = base_perm.predict(one_struct, one_surf_base)
            _ = base_human.predict(one_struct, one_surf_base)

        base_e2e_gpu_f16_ms = _measure_ms(base_e2e_f16)
        base_vram_f16_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

    del sig_base_f16
    _clear_cuda()

    # Experimental SigLIP-SO400M-384 (fp16) + DINOv2-Small (fp16) + SO400M heads.
    so_perm, _ = load_ensemble_safetensors(EXP_PERM_SO400M_CKPT, device=str(device))
    so_human, _ = load_ensemble_safetensors(EXP_HUMAN_SO400M_CKPT, device=str(device))
    so_proc = AutoImageProcessor.from_pretrained(SO400M_MODEL)
    so_model_f16 = AutoModel.from_pretrained(SO400M_MODEL, torch_dtype=torch.float16).to(device).eval()
    so_inputs_f16 = so_proc(images=[rgb_img], return_tensors="pt").to(device)
    so_inputs_f16["pixel_values"] = so_inputs_f16["pixel_values"].to(dtype=torch.float16)
    batch_surf_so = torch.randn(64, 1164, dtype=torch.float32, device=device)
    one_surf_so = batch_surf_so[:1]

    with torch.no_grad():
        so_head_b64_ms = round(_measure_ms(lambda: so_perm.predict(batch_struct, batch_surf_so), warmup=20, runs=100) / 64.0, 4)
        so_head_single_prealloc_ms = _measure_ms(lambda: so_human.predict(one_struct, one_surf_so), warmup=20, runs=100)
        so_f16_ms = _measure_ms(lambda: so_model_f16.get_image_features(**so_inputs_f16))

        def so_e2e_f16() -> None:
            _ = dino_model_f16(**dino_inputs_f16).last_hidden_state[:, 0].float()
            s_out = so_model_f16.get_image_features(**so_inputs_f16)
            if not isinstance(s_out, torch.Tensor):
                s_out = s_out.pooler_output
            _ = so_perm.predict(one_struct, one_surf_so)
            _ = so_human.predict(one_struct, one_surf_so)

        so_e2e_gpu_f16_ms = _measure_ms(so_e2e_f16)
        so_vram_f16_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

    del dino_model_f16, so_model_f16, so_perm, so_human, base_perm, base_human
    _clear_cuda()

    # Actual PlanishUIScorer.score_image() wall-clock (disk read + wireframe + palette + DOM + HF proc + GPU).
    scorer_base = PlanishUIScorer()
    assert scorer_base.load(ACTIVE_PERM_CKPT, ACTIVE_HUMAN_CKPT)
    base_wall_ms = _measure_ms(lambda: scorer_base.score_image(sample_png, html_path=sample_html), warmup=5, runs=30)
    del scorer_base
    _clear_cuda()

    scorer_so = PlanishUIScorer()
    assert scorer_so.load(EXP_PERM_SO400M_CKPT, EXP_HUMAN_SO400M_CKPT)
    so_wall_ms = _measure_ms(lambda: scorer_so.score_image(sample_png, html_path=sample_html), warmup=5, runs=25)
    del scorer_so
    _clear_cuda()

    return {
        "sample_png": str(sample_png.relative_to(REPO_ROOT)),
        "cpu_features_ms": cpu_feats_ms,
        "planish_v05_siglip_base": {
            "head_only_batched_b64_ms_per_page": base_head_b64_ms,
            "head_only_single_prealloc_ms": base_head_single_prealloc_ms,
            "head_only_single_eager_ms": base_head_single_eager_ms,
            "dino_small_fp32_ms": dino_f32_ms,
            "dino_small_fp16_ms": dino_f16_ms,
            "siglip_base_224_fp32_ms": sig_base_f32_ms,
            "siglip_base_224_fp16_ms": sig_base_f16_ms,
            "e2e_gpu_backbone_plus_both_heads_fp32_ms": base_e2e_gpu_f32_ms,
            "e2e_gpu_backbone_plus_both_heads_fp16_ms": base_e2e_gpu_f16_ms,
            "e2e_full_score_image_wall_fp32_ms": base_wall_ms,
            "vram_peak_fp32_mb": base_vram_f32_mb,
            "vram_peak_fp16_mb": base_vram_f16_mb,
        },
        "planish_phase8_siglip_so400m": {
            "head_only_batched_b64_ms_per_page": so_head_b64_ms,
            "head_only_single_prealloc_ms": so_head_single_prealloc_ms,
            "dino_small_fp16_ms": dino_f16_ms,
            "siglip_so400m_384_fp16_ms": so_f16_ms,
            "e2e_gpu_backbone_plus_both_heads_fp16_ms": so_e2e_gpu_f16_ms,
            "e2e_full_score_image_wall_fp32_ms": so_wall_ms,
            "vram_peak_fp16_mb": so_vram_f16_mb,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 8.")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__}")

    # Load frozen Phase 2A / WebDev v1 / TASTE states (exact parity with Phase 2D & Track 1).
    phase2a_base = phase2c._load_phase2a_state()
    webdev_v1_base = phase2c._load_webdev_data(device)
    taste_base = phase2c._load_taste_data(device)

    so400m_cache = np.load(RIVAL_CACHE_DIR / "siglip_so400m.npz")
    laion_cache = np.load(RIVAL_CACHE_DIR / "laion_aesthetic_v2.npz")
    pick_cache = np.load(RIVAL_CACHE_DIR / "pickscore_v1.npz")

    assert so400m_cache["taste_embs"].shape[0] == len(taste_base["siglip_rgb"])
    assert so400m_cache["webdev_embs"].shape[0] == len(webdev_v1_base["siglip_rgb"])
    assert so400m_cache["p2a_embs"].shape[0] == len(phase2a_base["v_det"])

    # Build SO400M phi_surf views using exact same palette moments block from existing phi_surf.
    p2a_palette = phase2a_base["phi_surf"][:, 768:]
    wd1_palette = webdev_v1_base["phi_surf"][:, 768:]
    ts_palette = taste_base["phi_surf"][:, 768:]

    phase2a_so = {
        **phase2a_base,
        "phi_surf": np.hstack([so400m_cache["p2a_embs"].astype(np.float32), p2a_palette.astype(np.float32)]),
    }
    webdev_v1_so = {
        **webdev_v1_base,
        "phi_surf": np.hstack([so400m_cache["webdev_embs"].astype(np.float32), wd1_palette.astype(np.float32)]),
        "siglip_rgb": so400m_cache["webdev_embs"].astype(np.float32),
    }
    taste_so = {
        **taste_base,
        "phi_surf": np.hstack([so400m_cache["taste_embs"].astype(np.float32), ts_palette.astype(np.float32)]),
        "siglip_rgb": so400m_cache["taste_embs"].astype(np.float32),
    }

    # 1. Train permissive SO400M head on Phase 2A v2.
    print("\n--- [1/5] Training Permissive Head on SigLIP-SO400M-384 ---")
    perm_so_ens, p2a_perm_so_metrics = _train_permissive_so400m(phase2a_so, device)
    print(json.dumps(p2a_perm_so_metrics, indent=2))

    # 2. Train human-taste SO400M head using Phase 2D frozen hybrid basis + taste_refine recipe.
    print("\n--- [2/5] Phase 2D Validation Sweep on SigLIP-SO400M-384 ---")
    struct_dim = int(phase2a_so["phi_struct"].shape[1])
    p2a_so_tensors = {
        "phi_struct": torch.tensor(phase2a_so["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(phase2a_so["phi_surf"], dtype=torch.float32, device=device),
        "v_det": torch.tensor(phase2a_so["v_det"], dtype=torch.float32, device=device),
        "slop_labels": torch.tensor(phase2a_so["slop_labels"], dtype=torch.float32, device=device),
        "train_idx_np": phase2a_so["train_idx"],
        "slop_train_idx": torch.tensor(phase2a_so["slop_train_idx"], dtype=torch.long, device=device),
        "cb_src": torch.tensor([pair[0] for pair in phase2a_so["craft_break_train"]], dtype=torch.long, device=device),
        "cb_dst": torch.tensor([pair[1] for pair in phase2a_so["craft_break_train"]], dtype=torch.long, device=device),
        "ss_src": torch.tensor([pair[0] for pair in phase2a_so["style_shift_train"]], dtype=torch.long, device=device),
        "ss_dst": torch.tensor([pair[1] for pair in phase2a_so["style_shift_train"]], dtype=torch.long, device=device),
    }
    wd1_so_inner = phase2c._build_webdev_tensors(webdev_v1_so, webdev_v1_so["inner_train_pairs"], device)
    ts_so_inner = phase2c._build_taste_tensors(taste_so, taste_so["inner_train_idx"], device)
    num_evaluators = len(taste_so["evaluator_ids"])

    sweep_configs = [
        {"name": "k20_f12_b1.5_p0.5_cb4.0_ss2.0", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.5, "lam_preserve": 0.5, "cb_weight": 4.0, "ss_weight": 2.0, "delta_human_reg": 0.5},
        {"name": "k20_f12_b1.5_p1.0_cb5.0_ss2.5", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.5, "lam_preserve": 1.0, "cb_weight": 5.0, "ss_weight": 2.5, "delta_human_reg": 1.0},
        {"name": "k24_f8_b1.5_p1.0_cb5.0_ss2.5", "k_taste": 24, "k_fisher": 8, "beta_fisher": 1.5, "lam_preserve": 1.0, "cb_weight": 5.0, "ss_weight": 2.5, "delta_human_reg": 1.0},
        {"name": "k20_f12_b1.0_p0.3_cb5.0_ss2.0", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.0, "lam_preserve": 0.3, "cb_weight": 5.0, "ss_weight": 2.0, "delta_human_reg": 0.5},
    ]
    basis_cache: dict[tuple[int, int, float], np.ndarray] = {}
    best_cfg = sweep_configs[0]
    best_score = -1.0
    sweep_summary: list[dict[str, object]] = []
    for config in sweep_configs:
        basis_key = (int(config["k_taste"]), int(config["k_fisher"]), float(config["beta_fisher"]))
        if basis_key not in basis_cache:
            basis_cache[basis_key] = phase2d._build_hybrid_frozen_basis(
                phase2a_so["phi_surf"],
                phase2a_so["craft_break_train"],
                phase2a_so["style_shift_train"],
                taste_so["phi_surf"],
                taste_so["pairs"],
                taste_so["inner_train_idx"],
                webdev_v1_so["phi_surf"],
                webdev_v1_so["winners"],
                webdev_v1_so["inner_train_pairs"],
                struct_dim=struct_dim,
                k_taste=basis_key[0],
                k_fisher=basis_key[1],
                beta_fisher=basis_key[2],
                use_pluralistic=True,
            )
        sweep_ens, _ = phase2d._train_frozen_basis_ensemble(
            p2a_so_tensors,
            wd1_so_inner,
            ts_so_inner,
            num_evaluators,
            basis_cache[basis_key],
            device,
            k_taste=int(config["k_taste"]),
            lam_preserve=float(config["lam_preserve"]),
            cb_weight=float(config["cb_weight"]),
            ss_weight=float(config["ss_weight"]),
            delta_human_reg=float(config["delta_human_reg"]),
            use_pluralistic=True,
            epochs=220,
        )
        wd_c, wd_t, wd_s = phase2c._encode_ensemble_features(sweep_ens, wd1_so_inner["phi_struct"], wd1_so_inner["phi_surf"])
        wd_val_res, _ = phase2c._eval_webdev_bt(
            np.hstack([wd_t, wd_c[:, None], wd_s[:, None]]),
            webdev_v1_so["winners"],
            webdev_v1_so["craft_matched"],
            webdev_v1_so["inner_train_pairs"],
            webdev_v1_so["inner_val_pairs"],
        )
        _, ts_t, _ = phase2c._encode_ensemble_features(sweep_ens, ts_so_inner["phi_struct"], ts_so_inner["phi_surf"])
        ts_val = phase2c._eval_taste_dual_probes(
            ts_t, taste_so["pairs"], taste_so["inner_train_idx"], taste_so["inner_val_idx"], taste_so["is_contested"],
            f"val:{config['name']}", verbose=False,
        )
        val_score = (
            float(ts_val["bt_probe_per_designer_contested_acc"] or 0.0)
            + 0.5 * float(ts_val["bt_probe_per_designer_acc"])
            + 0.5 * float(ts_val["proto_per_designer_acc"])
            + 0.5 * float(wd_val_res["acc_all"])
        )
        sweep_summary.append({
            "config": config["name"],
            "val_score": round(val_score, 4),
            "taste_proto": ts_val["proto_per_designer_acc"],
            "taste_bt": ts_val["bt_probe_per_designer_acc"],
            "webdev_val": wd_val_res["acc_all"],
        })
        print(f"  {config['name']}: proto={ts_val['proto_per_designer_acc']:.4f} bt={ts_val['bt_probe_per_designer_acc']:.4f} wd_val={wd_val_res['acc_all']:.4f} score={val_score:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_cfg = config

    print(f"Selected SO400M human-taste config: {best_cfg['name']}")
    wd1_so_full = phase2c._build_webdev_tensors(webdev_v1_so, webdev_v1_so["train_pairs"], device)
    ts_so_full = phase2c._build_taste_tensors(taste_so, taste_so["train_idx"], device)
    w_frozen_so = phase2d._build_hybrid_frozen_basis(
        phase2a_so["phi_surf"],
        phase2a_so["craft_break_train"],
        phase2a_so["style_shift_train"],
        taste_so["phi_surf"],
        taste_so["pairs"],
        taste_so["train_idx"],
        webdev_v1_so["phi_surf"],
        webdev_v1_so["winners"],
        webdev_v1_so["train_pairs"],
        struct_dim=struct_dim,
        k_taste=int(best_cfg["k_taste"]),
        k_fisher=int(best_cfg["k_fisher"]),
        beta_fisher=float(best_cfg["beta_fisher"]),
        use_pluralistic=True,
    )
    human_so_ens, human_so_train_stats = phase2d._train_frozen_basis_ensemble(
        p2a_so_tensors,
        wd1_so_full,
        ts_so_full,
        num_evaluators,
        w_frozen_so,
        device,
        k_taste=int(best_cfg["k_taste"]),
        lam_preserve=float(best_cfg["lam_preserve"]),
        cb_weight=float(best_cfg["cb_weight"]),
        ss_weight=float(best_cfg["ss_weight"]),
        delta_human_reg=float(best_cfg["delta_human_reg"]),
        use_pluralistic=True,
        epochs=220,
    )
    p2a_human_so_metrics = phase2c._strip_private(phase2c._evaluate_phase2a_metrics(human_so_ens, phase2a_so, device, split="test"))
    save_ensemble_safetensors(
        human_so_ens,
        EXP_HUMAN_SO400M_CKPT,
        metadata={
            "license": "Apache-2.0 / MIT / CC-BY-4.0 compatible",
            "phase": "8_siglip_so400m_human_taste_exp",
            "struct_backbone": DINO_MODEL,
            "surf_backbone": SO400M_MODEL,
            "selected_config": best_cfg["name"],
            "p2a_disentanglement_ratio": p2a_human_so_metrics["disentanglement_ratio"],
        },
    )

    # 3. Evaluate on TASTE (6,570 strict image-disjoint pairs) & WebDev Arena v1 (n=89) & Slop.
    print("\n--- [3/5] Strict TASTE (6,570) + WebDev Arena v1 (89) Head-to-Head ---")
    base_perm_ens, _ = load_ensemble_safetensors(ACTIVE_PERM_CKPT, device=str(device))
    base_human_ens, _ = load_ensemble_safetensors(ACTIVE_HUMAN_CKPT, device=str(device))

    _, ts_emb_base_human, _ = phase2c._encode_ensemble_features(
        base_human_ens,
        torch.tensor(taste_base["phi_struct"], dtype=torch.float32, device=device),
        torch.tensor(taste_base["phi_surf"], dtype=torch.float32, device=device),
    )
    _, ts_emb_so_human, _ = phase2c._encode_ensemble_features(
        human_so_ens, ts_so_full["phi_struct"], ts_so_full["phi_surf"]
    )

    t_base_human = phase2c._eval_taste_dual_probes(ts_emb_base_human, taste_base["pairs"], taste_base["train_idx"], taste_base["test_idx"], taste_base["is_contested"], "planish_v05_base")
    t_so_human = phase2c._eval_taste_dual_probes(ts_emb_so_human, taste_so["pairs"], taste_so["train_idx"], taste_so["test_idx"], taste_so["is_contested"], "planish_so400m_exp")
    t_raw_base = phase2c._eval_taste_dual_probes(taste_base["siglip_rgb"], taste_base["pairs"], taste_base["train_idx"], taste_base["test_idx"], taste_base["is_contested"], "siglip_base_768d")
    t_raw_so = phase2c._eval_taste_dual_probes(so400m_cache["taste_embs"], taste_base["pairs"], taste_base["train_idx"], taste_base["test_idx"], taste_base["is_contested"], "siglip_so400m_1152d")
    t_laion = phase2c._eval_taste_dual_probes(laion_cache["taste_embs"], taste_base["pairs"], taste_base["train_idx"], taste_base["test_idx"], taste_base["is_contested"], "laion_clip_l14_probe")
    t_pick = phase2c._eval_taste_dual_probes(pick_cache["taste_embs"], taste_base["pairs"], taste_base["train_idx"], taste_base["test_idx"], taste_base["is_contested"], "pickscore_h14_probe")

    def _eval_wd_ens(ens: PlanishUIEnsemble, struct_np: np.ndarray, surf_np: np.ndarray, wd_dict: dict[str, object]):
        c_np, t_np, s_np = phase2c._encode_ensemble_features(
            ens,
            torch.tensor(struct_np, dtype=torch.float32, device=device),
            torch.tensor(surf_np, dtype=torch.float32, device=device),
        )
        return phase2c._eval_webdev_bt(
            np.hstack([t_np, c_np[:, None], s_np[:, None]]),
            wd_dict["winners"],
            wd_dict["craft_matched"],
            wd_dict["train_pairs"],
            wd_dict["test_pairs"],
        )

    wd1_base_perm, wd1_base_perm_c = _eval_wd_ens(base_perm_ens, webdev_v1_base["phi_struct"], webdev_v1_base["phi_surf"], webdev_v1_base)
    wd1_base_human, wd1_base_human_c = _eval_wd_ens(base_human_ens, webdev_v1_base["phi_struct"], webdev_v1_base["phi_surf"], webdev_v1_base)
    wd1_so_perm, wd1_so_perm_c = _eval_wd_ens(perm_so_ens, webdev_v1_so["phi_struct"], webdev_v1_so["phi_surf"], webdev_v1_so)
    wd1_so_human, wd1_so_human_c = _eval_wd_ens(human_so_ens, webdev_v1_so["phi_struct"], webdev_v1_so["phi_surf"], webdev_v1_so)
    wd1_raw_base, wd1_raw_base_c = phase2c._eval_webdev_bt(webdev_v1_base["siglip_rgb"], webdev_v1_base["winners"], webdev_v1_base["craft_matched"], webdev_v1_base["train_pairs"], webdev_v1_base["test_pairs"])
    wd1_raw_so, wd1_raw_so_c = phase2c._eval_webdev_bt(so400m_cache["webdev_embs"], webdev_v1_base["winners"], webdev_v1_base["craft_matched"], webdev_v1_base["train_pairs"], webdev_v1_base["test_pairs"])
    wd1_laion, wd1_laion_c = phase2c._eval_webdev_bt(laion_cache["webdev_embs"], webdev_v1_base["winners"], webdev_v1_base["craft_matched"], webdev_v1_base["train_pairs"], webdev_v1_base["test_pairs"])
    wd1_pick, wd1_pick_c = phase2c._eval_webdev_bt(pick_cache["webdev_embs"], webdev_v1_base["winners"], webdev_v1_base["craft_matched"], webdev_v1_base["train_pairs"], webdev_v1_base["test_pairs"])

    # 4. Scaled WebDev Arena v2 (target test >= 300 pairs).
    print("\n--- [4/5] Scaled WebDev Arena v2 Head-to-Head ---")
    wd2, wd2_rivals = _load_webdev_v2_data(device)
    wd2_te = wd2["test_pairs"]
    wd2_tr = wd2["train_pairs"]
    wd2_w = wd2["winners"]
    wd2_cm = wd2["craft_matched"]
    print(f"WebDev v2 split: total={wd2['n_pairs']} train={len(wd2_tr)} test={len(wd2_te)} craft_matched_test={int(np.sum(wd2_cm[wd2_te]))}")

    wd2_craft_scores = wd2["v_det_a"][wd2_te] - wd2["v_det_b"][wd2_te]
    wd2_craft_preds = np.where(wd2_craft_scores > 0.0, 1, np.where(wd2_craft_scores < 0.0, 0, -1))
    wd2_craft_acc = round(float(np.mean(np.where(wd2_craft_preds == -1, 0.5, (wd2_craft_preds == wd2_w[wd2_te]).astype(float)))), 4)
    wd2_craft_corr = np.where(wd2_craft_preds == -1, False, wd2_craft_preds == wd2_w[wd2_te])

    wd2_base_perm, wd2_base_perm_c = _eval_wd_ens(base_perm_ens, wd2["phi_struct"], wd2["phi_surf_base"], wd2)
    wd2_base_human, wd2_base_human_c = _eval_wd_ens(base_human_ens, wd2["phi_struct"], wd2["phi_surf_base"], wd2)
    wd2_so_perm, wd2_so_perm_c = _eval_wd_ens(perm_so_ens, wd2["phi_struct"], wd2["phi_surf_so400m"], wd2)
    wd2_so_human, wd2_so_human_c = _eval_wd_ens(human_so_ens, wd2["phi_struct"], wd2["phi_surf_so400m"], wd2)
    wd2_raw_base, wd2_raw_base_c = phase2c._eval_webdev_bt(wd2["siglip_base_rgb"], wd2_w, wd2_cm, wd2_tr, wd2_te)
    wd2_raw_so, wd2_raw_so_c = phase2c._eval_webdev_bt(wd2["siglip_so400m_rgb"], wd2_w, wd2_cm, wd2_tr, wd2_te)
    wd2_laion_zs, wd2_laion_zs_c = _eval_scalar_webdev(wd2_rivals["laion_scores"], wd2_w, wd2_cm, wd2_te)
    wd2_laion_probe, wd2_laion_probe_c = phase2c._eval_webdev_bt(wd2_rivals["laion_embs"], wd2_w, wd2_cm, wd2_tr, wd2_te)
    wd2_pick_zs, wd2_pick_zs_c = _eval_scalar_webdev(wd2_rivals["pick_scores"], wd2_w, wd2_cm, wd2_te)
    wd2_pick_probe, wd2_pick_probe_c = phase2c._eval_webdev_bt(wd2_rivals["pick_embs"], wd2_w, wd2_cm, wd2_tr, wd2_te)

    # Free training ensembles before latency measurement.
    del base_perm_ens, base_human_ens, perm_so_ens, human_so_ens
    _clear_cuda()

    # 5. End-to-end latency and VRAM benchmarks.
    print("\n--- [5/5] End-to-End Latency & Peak VRAM Benchmarks ---")
    latency = _benchmark_latency_and_vram(device)
    print(json.dumps(latency, indent=2))

    # Slop summary (compute both aes_vs_clean and within_aes identically across all models).
    base_perm_cpu, _ = load_ensemble_safetensors(ACTIVE_PERM_CKPT, device="cpu")
    so_perm_cpu, _ = load_ensemble_safetensors(EXP_PERM_SO400M_CKPT, device="cpu")
    _, _, base_perm_slop_probs = phase2c._encode_ensemble_features(
        base_perm_cpu,
        torch.tensor(phase2a_base["phi_struct"], dtype=torch.float32),
        torch.tensor(phase2a_base["phi_surf"], dtype=torch.float32),
    )
    _, _, so_perm_slop_probs = phase2c._encode_ensemble_features(
        so_perm_cpu,
        torch.tensor(phase2a_so["phi_struct"], dtype=torch.float32),
        torch.tensor(phase2a_so["phi_surf"], dtype=torch.float32),
    )
    p2a_groups = phase2a_base["groups"]
    p2a_test_idx = phase2a_base["test_idx"]
    p2a_slop_y = phase2a_base["slop_labels"]
    clean_eval_idx = p2a_test_idx[np.isin(p2a_groups[p2a_test_idx], ["aescode_website", "aescode_component", "calibration_clean"])]
    aes_eval_idx = p2a_test_idx[np.isin(p2a_groups[p2a_test_idx], ["aescode_website", "aescode_component"])]
    slop_summary = {
        "planish_v05_base_perm": {
            "aes_vs_clean": round(float(roc_auc_score(p2a_slop_y[clean_eval_idx].astype(int), base_perm_slop_probs[clean_eval_idx])), 4),
            "within_aes": round(float(roc_auc_score(p2a_slop_y[aes_eval_idx].astype(int), base_perm_slop_probs[aes_eval_idx])), 4),
            "n_test": int(len(clean_eval_idx)),
            "n_within_aes": int(len(aes_eval_idx)),
        },
        "planish_so400m_perm": {
            "aes_vs_clean": round(float(roc_auc_score(p2a_slop_y[clean_eval_idx].astype(int), so_perm_slop_probs[clean_eval_idx])), 4),
            "within_aes": round(float(roc_auc_score(p2a_slop_y[aes_eval_idx].astype(int), so_perm_slop_probs[aes_eval_idx])), 4),
            "n_test": int(len(clean_eval_idx)),
            "n_within_aes": int(len(aes_eval_idx)),
        },
        "siglip_so400m_probe": _eval_slop_linear_probe(so400m_cache["p2a_embs"], phase2a_base),
        "laion_v2_zeroshot": _eval_slop_scalar(laion_cache["p2a_scores"], phase2a_base),
        "laion_v2_probe": _eval_slop_linear_probe(laion_cache["p2a_embs"], phase2a_base),
        "pickscore_v1_zeroshot": _eval_slop_scalar(pick_cache["p2a_scores"], phase2a_base),
        "pickscore_v1_probe": _eval_slop_linear_probe(pick_cache["p2a_embs"], phase2a_base),
    }

    output = {
        "phase": "phase8_siglip_so400m_backbone",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "so400m_human_taste_config": best_cfg,
        "so400m_human_taste_sweep": sweep_summary,
        "so400m_human_taste_train_stats": human_so_train_stats,
        "phase2a_so400m_perm_test": p2a_perm_so_metrics,
        "phase2a_so400m_human_test": p2a_human_so_metrics,
        "slop_comparison": slop_summary,
        "taste_strict_6570": {
            "planish_v05_base": phase2c._strip_private(t_base_human),
            "planish_so400m_exp": phase2c._strip_private(t_so_human),
            "siglip_base_768d": phase2c._strip_private(t_raw_base),
            "siglip_so400m_1152d": phase2c._strip_private(t_raw_so),
            "laion_clip_l14_probe": phase2c._strip_private(t_laion),
            "pickscore_h14_probe": phase2c._strip_private(t_pick),
            "mcnemar_so400m_exp_vs": {
                "planish_v05_base_proto": phase2c._compare_pair(t_so_human, t_base_human, "_proto_correct"),
                "planish_v05_base_bt": phase2c._compare_pair(t_so_human, t_base_human, "_bt_correct"),
                "siglip_base_proto": phase2c._compare_pair(t_so_human, t_raw_base, "_proto_correct"),
                "siglip_base_bt": phase2c._compare_pair(t_so_human, t_raw_base, "_bt_correct"),
                "siglip_so400m_raw_proto": phase2c._compare_pair(t_so_human, t_raw_so, "_proto_correct"),
                "siglip_so400m_raw_bt": phase2c._compare_pair(t_so_human, t_raw_so, "_bt_correct"),
                "laion_probe_proto": phase2c._compare_pair(t_so_human, t_laion, "_proto_correct"),
                "laion_probe_bt": phase2c._compare_pair(t_so_human, t_laion, "_bt_correct"),
                "pickscore_probe_proto": phase2c._compare_pair(t_so_human, t_pick, "_proto_correct"),
                "pickscore_probe_bt": phase2c._compare_pair(t_so_human, t_pick, "_bt_correct"),
            },
        },
        "webdev_arena_v1_n89": {
            "n_test": int(len(webdev_v1_base["test_pairs"])),
            "n_craft_matched": int(np.sum(webdev_v1_base["craft_matched"][webdev_v1_base["test_pairs"]])),
            "planish_v05_base_perm": wd1_base_perm,
            "planish_v05_base_human": wd1_base_human,
            "planish_so400m_perm": wd1_so_perm,
            "planish_so400m_human": wd1_so_human,
            "siglip_base_768d": wd1_raw_base,
            "siglip_so400m_1152d": wd1_raw_so,
            "laion_clip_l14_probe": wd1_laion,
            "pickscore_h14_probe": wd1_pick,
            "mcnemar_so400m_human_vs": {
                "planish_v05_base_perm": phase2c._mcnemar_exact(wd1_so_human_c, wd1_base_perm_c),
                "planish_v05_base_human": phase2c._mcnemar_exact(wd1_so_human_c, wd1_base_human_c),
                "siglip_base": phase2c._mcnemar_exact(wd1_so_human_c, wd1_raw_base_c),
                "siglip_so400m_raw": phase2c._mcnemar_exact(wd1_so_human_c, wd1_raw_so_c),
                "laion_probe": phase2c._mcnemar_exact(wd1_so_human_c, wd1_laion_c),
                "pickscore_probe": phase2c._mcnemar_exact(wd1_so_human_c, wd1_pick_c),
            },
        },
        "webdev_arena_v2_scaled": {
            "total_pairs": int(wd2["n_pairs"]),
            "train_pairs": int(len(wd2_tr)),
            "test_pairs": int(len(wd2_te)),
            "test_craft_matched": int(np.sum(wd2_cm[wd2_te])),
            "craft_only_vdet_acc": wd2_craft_acc,
            "planish_v05_base_perm": wd2_base_perm,
            "planish_v05_base_human": wd2_base_human,
            "planish_so400m_perm": wd2_so_perm,
            "planish_so400m_human": wd2_so_human,
            "siglip_base_768d": wd2_raw_base,
            "siglip_so400m_1152d": wd2_raw_so,
            "laion_v2_zeroshot": wd2_laion_zs,
            "laion_v2_probe": wd2_laion_probe,
            "pickscore_v1_zeroshot": wd2_pick_zs,
            "pickscore_v1_probe": wd2_pick_probe,
            "mcnemar_so400m_human_vs": {
                "craft_only": phase2c._mcnemar_exact(wd2_so_human_c, wd2_craft_corr),
                "planish_v05_base_perm": phase2c._mcnemar_exact(wd2_so_human_c, wd2_base_perm_c),
                "planish_v05_base_human": phase2c._mcnemar_exact(wd2_so_human_c, wd2_base_human_c),
                "siglip_base": phase2c._mcnemar_exact(wd2_so_human_c, wd2_raw_base_c),
                "siglip_so400m_raw": phase2c._mcnemar_exact(wd2_so_human_c, wd2_raw_so_c),
                "laion_zs": phase2c._mcnemar_exact(wd2_so_human_c, wd2_laion_zs_c),
                "laion_probe": phase2c._mcnemar_exact(wd2_so_human_c, wd2_laion_probe_c),
                "pickscore_zs": phase2c._mcnemar_exact(wd2_so_human_c, wd2_pick_zs_c),
                "pickscore_probe": phase2c._mcnemar_exact(wd2_so_human_c, wd2_pick_probe_c),
            },
            "mcnemar_so400m_perm_vs": {
                "planish_v05_base_perm": phase2c._mcnemar_exact(wd2_so_perm_c, wd2_base_perm_c),
                "siglip_so400m_raw": phase2c._mcnemar_exact(wd2_so_perm_c, wd2_raw_so_c),
                "laion_probe": phase2c._mcnemar_exact(wd2_so_perm_c, wd2_laion_probe_c),
                "pickscore_probe": phase2c._mcnemar_exact(wd2_so_perm_c, wd2_pick_probe_c),
            },
        },
        "latency_and_vram": latency,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 8 results to {OUT_PATH}")


if __name__ == "__main__":
    main()
