"""Phase 2A: Scaled UI Counterfactuals (>=100 CB + >=100 SS), Val Sweep & Supervised Slop Head.

Expands clean parents (all loupe-passing AesCode-358K pages + 12 calibration templates),
generates 2 craft-break + 2 WCAG-AAA style-shift clones per parent, renders in parallel
with `loupe`, runs a strict parent-grouped 60/20/20 train/val/test split, tunes
(lam_orth, lam_hsic, lam_cb_inv) strictly on validation, and evaluates a K=5
PlanishUIEnsemble ONCE on the untouched test split.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from PIL import Image
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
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

AES_DIR = REPO_ROOT / "data" / "aescode_slice"
CAL_DIR = REPO_ROOT / "fixtures" / "calibration"
P2_DIR = REPO_ROOT / "data" / "phase2a_cf"
CACHE_EMBS = P2_DIR / "phase2a_dual_embs.npz"
CKPT_OUT = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase2a_ui_scale_cf.json"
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


def _is_cliche_label(tokens: dict[str, bool]) -> int:
    has_gradient = bool(tokens.get("gradient"))
    has_template = bool(tokens.get("grid_3col")) or bool(tokens.get("rounded_card"))
    return 1 if (has_gradient and has_template) else 0


def _inject_craft_break(html_text: str, kind: int) -> str:
    if kind == 0:
        patch = """<style id="planish-cb">
          html, body { background: #eaeae6 !important; color: #d6d6d2 !important; }
          main, section, article, aside, header, footer, nav, div, p, h1, h2, h3, h4, span, a, li, td, th, label, button {
            color: #d6d6d2 !important;
            background-color: #eaeae6 !important;
            background-image: none !important;
            border-color: #e0e0dc !important;
          }
        </style>"""
    else:
        patch = """<style id="planish-cb">
          html, body { overflow-x: visible !important; background: #e6e8ec !important; }
          main, section, article, .container, .max-w-7xl, .max-w-6xl, body > div:first-of-type {
            min-width: 1850px !important;
          }
          h1, h2, h3, p, a, button, span {
            color: #cfd2d8 !important;
            background-color: #e6e8ec !important;
            background-image: none !important;
          }
        </style>"""
    if "</head>" in html_text:
        return html_text.replace("</head>", patch + "\n</head>", 1)
    return patch + html_text


STYLE_THEMES = [
    (
        "carbon_mono",
        "#111214",
        "#f5f5f2",
        "#1d2026",
        "#3a404c",
        "#f5f5f2",
        "#111214",
        "#93c5fd",
        "ui-monospace, SFMono-Regular, Menlo, monospace",
        "0px",
    ),
    (
        "warm_serif",
        "#fbf6ee",
        "#231811",
        "#f1e5d4",
        "#c9b399",
        "#7c2d12",
        "#fbf6ee",
        "#7c2d12",
        "Georgia, 'Times New Roman', serif",
        "12px",
    ),
    (
        "navy_blueprint",
        "#0f223d",
        "#edf4fc",
        "#183358",
        "#355a8a",
        "#bae6fd",
        "#0f223d",
        "#bae6fd",
        "ui-monospace, SFMono-Regular, Menlo, monospace",
        "2px",
    ),
    (
        "sage_editorial",
        "#f1f5ec",
        "#1c2e22",
        "#e2ebd9",
        "#a8bfa1",
        "#244c33",
        "#f6f8f2",
        "#1f452d",
        "Georgia, serif",
        "10px",
    ),
]


def _pick_themes_for_parent(parent_index: int, is_dark_parent: bool) -> list[tuple[str, ...]]:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    if is_dark_parent:
        ordered = [STYLE_THEMES[1], STYLE_THEMES[3], STYLE_THEMES[2], STYLE_THEMES[0]]
    else:
        ordered = [STYLE_THEMES[0], STYLE_THEMES[2], STYLE_THEMES[1], STYLE_THEMES[3]]
    start = parent_index % 2
    return [ordered[start], ordered[(start + 1) % 3]]


def _inject_style_shift(html_text: str, theme: tuple[str, ...]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    _, bg, fg, surface, border, accent, accent_fg, link_fg, font_stack, radius = theme
    # Enforce WCAG-AAA contrast without creating zero-padding opaque boxes or turning border-transparent visible.
    patch = f"""<style id="planish-ss">
      html, body {{
        background-color: {bg} !important;
        background-image: none !important;
        color: {fg} !important;
        font-family: {font_stack} !important;
      }}
      body *:not(svg):not(svg *):not(img):not(canvas):not(video):not(iframe) {{
        background-color: transparent !important;
        background-image: none !important;
        color: {fg} !important;
        -webkit-text-fill-color: {fg} !important;
        -webkit-background-clip: border-box !important;
        background-clip: border-box !important;
        box-shadow: none !important;
      }}
      body *:not(svg):not(svg *):not(i):not(.fa):not(.fas):not(.far):not(.fab):not(.fal):not(.fad):not([class*="fa-"]):not(.material-icons):not([class*="lucide"]) {{
        font-family: {font_stack} !important;
      }}
      header, nav, footer {{
        background-color: {surface} !important;
      }}
      :is([class*="bg-white"], [class*="bg-gray-"], [class*="bg-slate-"], [class*="bg-zinc-"], [class*="bg-neutral-"], [class*="bg-stone-"], [class*="bg-indigo-"], [class*="bg-purple-"], [class*="bg-blue-"], [class*="bg-night"]):is([class*="p-4"], [class*="p-5"], [class*="p-6"], [class*="p-8"], [class*="px-6"][class*="py-"], [class*="px-4"][class*="py-"]):not(button):not(a):not([role="button"]):not(input):not(select):not(textarea),
      .card, .cell, .tile, .box, .sheet, .entry, .kpi, .panel, .plate, blockquote, pre, table {{
        background-color: {surface} !important;
        border-radius: {radius} !important;
      }}
      [class*="border-gray"], [class*="border-slate"], [class*="border-zinc"], [class*="border-neutral"],
      [class*="border-white"], [class*="border-black"], [class*="border-indigo"], [class*="border-purple"],
      [class*="border-blue"], .card, .panel, .tile, .box, .sheet, .kpi, table, td, th {{
        border-color: {border} !important;
      }}
      html body a {{
        background-color: transparent !important;
        color: {link_fg} !important;
        -webkit-text-fill-color: {link_fg} !important;
      }}
      html body :is(.btn, .cta, .btn-primary, .btn-secondary, .nav-cta),
      html body button[class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]),
      html body a[class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]),
      html body [role="button"][class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]) {{
        background-color: {accent} !important;
        color: {accent_fg} !important;
        -webkit-text-fill-color: {accent_fg} !important;
        border-color: {accent} !important;
        border-radius: {radius} !important;
      }}
      html body :is(.btn, .cta, .btn-primary, .btn-secondary, .nav-cta) *,
      html body button[class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]) *,
      html body a[class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]) *,
      html body [role="button"][class*="bg-"]:is([class*="px-"], [class*="py-"], [class*="p-"]) * {{
        color: {accent_fg} !important;
        -webkit-text-fill-color: {accent_fg} !important;
      }}
      html body input:not([type="range"]):not([type="checkbox"]):not([type="radio"]),
      html body select,
      html body textarea {{
        background-color: {surface} !important;
        color: {fg} !important;
        -webkit-text-fill-color: {fg} !important;
        border-color: {border} !important;
        border-radius: {radius} !important;
      }}
      html body .track {{ background-color: {bg} !important; }}
      html body .fill, html body .dial {{ background-color: {accent} !important; color: {accent_fg} !important; -webkit-text-fill-color: {accent_fg} !important; }}
    </style>"""
    if "</head>" in html_text:
        return html_text.replace("</head>", patch + "\n</head>", 1)
    return patch + html_text


def _render_one_loupe(
    item: dict[str, object],
    proof_dir: Path,
    loupe_cmd: list[str],
) -> tuple[dict[str, object], dict[str, object] | None, Path | None, str | None]:
    desktop_png = proof_dir / "desktop-light.png"
    json_cache = proof_dir / "loupe_report.json"
    if desktop_png.exists() and json_cache.exists():
        try:
            return item, json.loads(json_cache.read_text(encoding="utf-8")), desktop_png, None
        except json.JSONDecodeError:
            pass

    proof_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *loupe_cmd,
        "--file",
        str(item["path"]),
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
            timeout=50,
        )
    except subprocess.TimeoutExpired:
        return item, None, None, "timeout"
    raw = completed.stdout.strip()
    if not raw:
        return item, None, None, f"empty_stdout: {completed.stderr[:120]}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return item, None, None, f"json_error: {error}"
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not desktop_png.exists():
        return item, payload, None, "missing_png"
    return item, payload, desktop_png, None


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
    slop_target: torch.Tensor,
    train_idx: np.ndarray,
    slop_train_idx: np.ndarray,
    cb_pairs: list[tuple[int, int]],
    ss_pairs: list[tuple[int, int]],
    device: torch.device,
    *,
    lam_orth: float,
    lam_hsic: float,
    lam_cb_inv: float,
    lam_ss_craft: float,
    lam_ss_sep: float = 1.5,
    seed: int = 42,
    epochs: int = 240,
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
    slop_tensor = torch.tensor(slop_train_idx, dtype=torch.long, device=device)

    for _ in range(epochs):
        head.train()
        optimizer.zero_grad()
        craft_pred, taste_pred, _, craft_latent = head(phi_struct[tr_tensor], phi_surf[tr_tensor])
        craft_loss = functional.binary_cross_entropy(torch.clamp(craft_pred, 1e-5, 1.0 - 1e-5), v_det[tr_tensor])

        _, _, slop_pred, _ = head(phi_struct[slop_tensor], phi_surf[slop_tensor])
        slop_loss = functional.binary_cross_entropy(torch.clamp(slop_pred, 1e-5, 1.0 - 1e-5), slop_target[slop_tensor])

        taste_std = torch.sqrt(torch.var(taste_pred, dim=0) + 1e-6)
        spread_loss = torch.mean(torch.relu(0.12 - taste_std))

        ss_sep = head.craft_proj.weight.new_tensor(0.0)
        ss_craft_inv = head.craft_proj.weight.new_tensor(0.0)
        if ss_pairs:
            src_idx = torch.tensor([pair[0] for pair in ss_pairs], dtype=torch.long, device=device)
            dst_idx = torch.tensor([pair[1] for pair in ss_pairs], dtype=torch.long, device=device)
            c_src, t_src, _, _ = head(phi_struct[src_idx], phi_surf[src_idx])
            c_dst, t_dst, _, _ = head(phi_struct[dst_idx], phi_surf[dst_idx])
            # Stronger style-shift margin: push distinct themes toward cos <= 0.0.
            ss_sep = torch.mean(torch.relu(torch.sum(t_src * t_dst, dim=-1)) ** 2)
            ss_craft_inv = torch.mean((c_src - c_dst) ** 2)

        cb_taste_inv = head.craft_proj.weight.new_tensor(0.0)
        if cb_pairs:
            src_idx = torch.tensor([pair[0] for pair in cb_pairs], dtype=torch.long, device=device)
            dst_idx = torch.tensor([pair[1] for pair in cb_pairs], dtype=torch.long, device=device)
            _, t_src, _, _ = head(phi_struct[src_idx], phi_surf[src_idx])
            _, t_dst, _, _ = head(phi_struct[dst_idx], phi_surf[dst_idx])
            cb_taste_inv = torch.mean(1.0 - torch.sum(t_src * t_dst, dim=-1))

        orth_loss = head.weight_orthogonality_loss() if lam_orth > 0.0 else head.craft_proj.weight.new_tensor(0.0)
        hsic_loss = linear_hsic(craft_latent, taste_pred) if lam_hsic > 0.0 else head.craft_proj.weight.new_tensor(0.0)

        total_loss = (
            craft_loss
            + 0.6 * slop_loss
            + 0.5 * spread_loss
            + lam_ss_sep * ss_sep
            + lam_ss_craft * ss_craft_inv
            + lam_cb_inv * cb_taste_inv
            + lam_orth * orth_loss
            + lam_hsic * hsic_loss
        )
        total_loss.backward()
        optimizer.step()

    head.eval()
    return head


def _evaluate_predictions(
    craft_np: np.ndarray,
    std_np: np.ndarray,
    taste_np: np.ndarray,
    slop_np: np.ndarray,
    v_det_np: np.ndarray,
    slop_label_np: np.ndarray,
    eval_idx: np.ndarray,
    cb_pairs: list[tuple[int, int]],
    ss_pairs: list[tuple[int, int]],
    groups: np.ndarray,
) -> dict[str, object]:
    mae = float(np.mean(np.abs(craft_np[eval_idx] - v_det_np[eval_idx])))
    binary_pass = (v_det_np[eval_idx] >= 0.75).astype(int)
    craft_auroc = float(roc_auc_score(binary_pass, craft_np[eval_idx])) if len(np.unique(binary_pass)) > 1 else None

    cb_c_diffs = [abs(float(craft_np[a] - craft_np[b])) for a, b in cb_pairs]
    cb_t_dists = [1.0 - float(np.dot(taste_np[a], taste_np[b])) for a, b in cb_pairs]
    ss_c_diffs = [abs(float(craft_np[a] - craft_np[b])) for a, b in ss_pairs]
    ss_t_dists = [1.0 - float(np.dot(taste_np[a], taste_np[b])) for a, b in ss_pairs]

    cb_t_mean = float(np.mean(cb_t_dists)) if cb_t_dists else 0.0
    ss_t_mean = float(np.mean(ss_t_dists)) if ss_t_dists else 0.0
    disentangle_ratio = float(ss_t_mean / (cb_t_mean + 0.05))

    eval_groups = groups[eval_idx]
    aes_eval = eval_idx[np.isin(eval_groups, ["aescode_website", "aescode_component"])]
    clean_eval = eval_idx[eval_groups == "calibration_clean"]
    slop_eval = np.concatenate([aes_eval, clean_eval]) if len(clean_eval) else aes_eval
    slop_y_all = slop_label_np[slop_eval].astype(int)
    slop_auroc_all = float(roc_auc_score(slop_y_all, slop_np[slop_eval])) if len(np.unique(slop_y_all)) > 1 else None
    slop_y_in = slop_label_np[aes_eval].astype(int)
    slop_auroc_in = float(roc_auc_score(slop_y_in, slop_np[aes_eval])) if len(np.unique(slop_y_in)) > 1 else None

    # Pairwise base-only aes vs clean AUROC
    y_aes_vs_clean = np.isin(groups[slop_eval], ["aescode_website", "aescode_component"]).astype(int)
    slop_aes_vs_clean = float(roc_auc_score(y_aes_vs_clean, slop_np[slop_eval])) if len(np.unique(y_aes_vs_clean)) > 1 else None

    aes_mask = np.isin(groups, ["aescode_website", "aescode_component"])
    cal_mask = groups == "calibration_clean"
    return {
        "craft_mae": mae,
        "craft_auroc_ge_075": craft_auroc,
        "cb_n": len(cb_pairs),
        "cb_craft_diff": float(np.mean(cb_c_diffs)) if cb_c_diffs else None,
        "cb_taste_dist": cb_t_mean,
        "ss_n": len(ss_pairs),
        "ss_craft_diff": float(np.mean(ss_c_diffs)) if ss_c_diffs else None,
        "ss_taste_dist": ss_t_mean,
        "disentanglement_ratio": disentangle_ratio,
        "slop_auroc_aes_vs_clean": slop_aes_vs_clean,
        "slop_auroc_cliche_all": slop_auroc_all,
        "slop_auroc_within_aes": slop_auroc_in,
        "uncertainty_mean_aes": float(np.mean(std_np[aes_mask])) if np.any(aes_mask) else 0.0,
        "uncertainty_mean_cal": float(np.mean(std_np[cal_mask])) if np.any(cal_mask) else 0.0,
        "_raw_cb_t_dists": cb_t_dists,
        "_raw_ss_t_dists": ss_t_dists,
        "_raw_ss_c_diffs": ss_c_diffs,
    }


def _strip_private(metrics: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in metrics.items() if not key.startswith("_")}


def main() -> None:
    device = _get_device()
    loupe_cmd = _resolve_loupe()
    base_pages_dir = AES_DIR / "pages"
    base_proofs_dir = AES_DIR / "proofs"
    cf_html_dir = P2_DIR / "html"
    cf_proofs_dir = P2_DIR / "proofs"
    cf_html_dir.mkdir(parents=True, exist_ok=True)
    cf_proofs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load the 120 sequential AesCode pages + 12 calibration templates (reusing Phase 1B proofs).
    base_items: list[dict[str, object]] = []
    for path in sorted(base_pages_dir.glob("aes_*.html")):
        group = "aescode_website" if path.stem.startswith("aes_web_") else "aescode_component"
        text = path.read_text(encoding="utf-8", errors="replace")
        tokens = _cliche_tokens(text)
        base_items.append(
            {
                "id": path.stem,
                "group": group,
                "parent_id": path.stem,
                "path": str(path),
                "proof_dir": str(base_proofs_dir / path.stem),
                "tokens": tokens,
                "cliche": _is_cliche_label(tokens),
            }
        )
    for path in sorted(CAL_DIR.glob("*.html")):
        item_id = f"cal_{path.stem}"
        text = path.read_text(encoding="utf-8", errors="replace")
        tokens = _cliche_tokens(text)
        base_items.append(
            {
                "id": item_id,
                "group": "calibration_clean",
                "parent_id": item_id,
                "path": str(path),
                "proof_dir": str(base_proofs_dir / item_id),
                "tokens": tokens,
                "cliche": _is_cliche_label(tokens),
            }
        )

    # Identify clean parents (loupe V_det >= 0.85) from cached proofs.
    clean_parents: list[dict[str, object]] = []
    for item in base_items:
        report_path = Path(str(item["proof_dir"])) / "loupe_report.json"
        png_path = Path(str(item["proof_dir"])) / "desktop-light.png"
        if not report_path.exists() or not png_path.exists():
            continue
        craft = compute_loupe_vdet(json.loads(report_path.read_text(encoding="utf-8")))
        if float(craft["v_det"]) >= 0.85:
            with Image.open(png_path) as raw_img:
                rgb_arr = np.asarray(raw_img.convert("RGB"), dtype=np.float32)
            if float(np.std(rgb_arr)) < 3.0:
                continue
            mean_lum = float(np.mean(rgb_arr))
            clean_parents.append({**item, "parent_vdet": float(craft["v_det"]), "is_dark": mean_lum < 110.0})

    print(f"Found {len(clean_parents)} clean parents (V_det >= 0.85) out of {len(base_items)} base pages")

    # 2. Generate 2 craft-break + 2 style-shift clones per clean parent.
    all_items = list(base_items)
    cf_specs: list[tuple[str, str, str]] = []
    for pos, parent in enumerate(clean_parents):
        parent_html = Path(str(parent["path"])).read_text(encoding="utf-8", errors="replace")
        for cb_kind in (0, 1):
            cb_id = f"p2_cb{cb_kind}_{parent['id']}"
            cb_path = cf_html_dir / f"{cb_id}.html"
            if not cb_path.exists():
                cb_path.write_text(_inject_craft_break(parent_html, cb_kind), encoding="utf-8")
            tokens = _cliche_tokens(cb_path.read_text(encoding="utf-8", errors="replace"))
            all_items.append(
                {
                    "id": cb_id,
                    "group": "cf_craft_break",
                    "parent_id": str(parent["id"]),
                    "path": str(cb_path),
                    "proof_dir": str(cf_proofs_dir / cb_id),
                    "tokens": tokens,
                    "cliche": _is_cliche_label(tokens),
                }
            )
            cf_specs.append(("craft_break", str(parent["id"]), cb_id))

        themes = _pick_themes_for_parent(pos, bool(parent["is_dark"]))
        for ss_idx, theme in enumerate(themes):
            ss_id = f"p2_ss{ss_idx}_{parent['id']}"
            ss_path = cf_html_dir / f"{ss_id}.html"
            if not ss_path.exists():
                ss_path.write_text(_inject_style_shift(parent_html, theme), encoding="utf-8")
            tokens = _cliche_tokens(ss_path.read_text(encoding="utf-8", errors="replace"))
            all_items.append(
                {
                    "id": ss_id,
                    "group": "cf_style_shift",
                    "parent_id": str(parent["id"]),
                    "path": str(ss_path),
                    "proof_dir": str(cf_proofs_dir / ss_id),
                    "tokens": tokens,
                    "cliche": _is_cliche_label(tokens),
                }
            )
            cf_specs.append(("style_shift", str(parent["id"]), ss_id))

    print(f"Total pages to inspect (base + Phase 2A clones): {len(all_items)} ({len(cf_specs)} CF clones)")

    # 3. Parallel cached loupe rendering (max_workers=4).
    t0 = time.perf_counter()
    kept_records: list[dict[str, object]] = []
    rgb_images: list[Image.Image] = []
    wire_images: list[Image.Image] = []
    palettes: list[np.ndarray] = []
    dom_stats: list[np.ndarray] = []
    errors = 0
    blanks = 0
    completed_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(_render_one_loupe, item, Path(str(item["proof_dir"])), loupe_cmd)
            for item in all_items
        ]
        for future in concurrent.futures.as_completed(futures):
            item, payload, png_path, err = future.result()
            completed_count += 1
            if completed_count % 50 == 0:
                print(f"  loupe progress {completed_count}/{len(all_items)} ({time.perf_counter() - t0:.1f}s)")
            if err is not None or payload is None or png_path is None:
                errors += 1
                continue
            with Image.open(png_path) as raw_img:
                rgb = raw_img.convert("RGB").copy()
            if float(np.std(np.asarray(rgb, dtype=np.float32))) < 3.0:
                blanks += 1
                continue
            craft = compute_loupe_vdet(payload)
            kept_records.append({**item, **craft})
            rgb_images.append(rgb)
            wire_images.append(make_wireframe_view(rgb))
            palettes.append(extract_palette_moments(rgb))
            dom_stats.append(extract_html_structural_stats(Path(str(item["path"]))))

    # Sort deterministically by id so splits and caches stay identical across runs.
    sort_order = np.argsort([str(rec["id"]) for rec in kept_records])
    kept_records = [kept_records[int(i)] for i in sort_order]
    rgb_images = [rgb_images[int(i)] for i in sort_order]
    wire_images = [wire_images[int(i)] for i in sort_order]
    palettes = [palettes[int(i)] for i in sort_order]
    dom_stats = [dom_stats[int(i)] for i in sort_order]

    id_to_index = {str(rec["id"]): i for i, rec in enumerate(kept_records)}
    v_det_np = np.array([float(rec["v_det"]) for rec in kept_records], dtype=np.float32)

    valid_cb: list[tuple[int, int]] = []
    valid_ss: list[tuple[int, int]] = []
    for kind, p_id, c_id in cf_specs:
        if p_id not in id_to_index or c_id not in id_to_index:
            continue
        src, dst = id_to_index[p_id], id_to_index[c_id]
        if kind == "craft_break" and (v_det_np[src] - v_det_np[dst]) >= 0.15:
            valid_cb.append((src, dst))
        elif kind == "style_shift" and abs(v_det_np[src] - v_det_np[dst]) <= 0.15:
            valid_ss.append((src, dst))

    print(
        f"Rendered {len(kept_records)}/{len(all_items)} (err={errors}, blank={blanks}) | "
        f"VALID CF yields: craft_break={len(valid_cb)}, style_shift={len(valid_ss)}"
    )

    # 4. Cache or compute CUDA dual-view embeddings.
    cache_key = f"v2:{len(kept_records)}:{len(valid_cb)}:{len(valid_ss)}"
    if CACHE_EMBS.exists():
        cached = np.load(CACHE_EMBS)
        if str(cached.get("key", "")) == cache_key:
            print(f"Loading cached embeddings from {CACHE_EMBS}")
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

    phi_struct_np = _unit_concat(dino_wire, np.vstack(dom_stats), weight=0.75)
    phi_surf_np = _unit_concat(siglip_rgb, np.vstack(palettes), weight=0.35)
    groups = np.array([str(rec["group"]) for rec in kept_records])
    slop_label_np = np.array([float(rec["cliche"]) for rec in kept_records], dtype=np.float32)
    parent_ids = np.array([str(rec["parent_id"]) for rec in kept_records])

    # 5. Strict parent-grouped 60% train / 20% val / 20% test split.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    train_idx, temp_idx = next(outer.split(phi_struct_np, v_det_np, groups=parent_ids))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(inner.split(phi_struct_np[temp_idx], v_det_np[temp_idx], groups=parent_ids[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_set, val_set, test_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    slop_train_idx = train_idx[np.isin(groups[train_idx], ["aescode_website", "aescode_component", "calibration_clean"])]

    def _filter_pairs(pairs: list[tuple[int, int]], subset: set[int]) -> list[tuple[int, int]]:
        return [(a, b) for a, b in pairs if a in subset and b in subset]

    cb_tr, cb_va, cb_te = _filter_pairs(valid_cb, train_set), _filter_pairs(valid_cb, val_set), _filter_pairs(valid_cb, test_set)
    ss_tr, ss_va, ss_te = _filter_pairs(valid_ss, train_set), _filter_pairs(valid_ss, val_set), _filter_pairs(valid_ss, test_set)
    print(
        f"Split 60/20/20: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} | "
        f"CB(tr={len(cb_tr)}, va={len(cb_va)}, te={len(cb_te)}) | "
        f"SS(tr={len(ss_tr)}, va={len(ss_va)}, te={len(ss_te)})"
    )

    phi_struct_t = torch.tensor(phi_struct_np, dtype=torch.float32, device=device)
    phi_surf_t = torch.tensor(phi_surf_np, dtype=torch.float32, device=device)
    v_det_t = torch.tensor(v_det_np, dtype=torch.float32, device=device)
    slop_t = torch.tensor(slop_label_np, dtype=torch.float32, device=device)

    # RGB-only supervised slop baseline (LogisticRegression on SigLIP RGB).
    rgb_clf = LogisticRegression(max_iter=500, random_state=SEED)
    rgb_clf.fit(siglip_rgb[slop_train_idx], slop_label_np[slop_train_idx].astype(int))
    rgb_slop_probs_te = rgb_clf.predict_proba(siglip_rgb[test_idx])[:, 1]
    aes_te_mask = np.isin(groups[test_idx], ["aescode_website", "aescode_component"])
    base_te_mask = np.isin(groups[test_idx], ["aescode_website", "aescode_component", "calibration_clean"])
    rgb_slop_auroc_within = (
        float(roc_auc_score(slop_label_np[test_idx][aes_te_mask].astype(int), rgb_slop_probs_te[aes_te_mask]))
        if len(np.unique(slop_label_np[test_idx][aes_te_mask].astype(int))) > 1
        else None
    )
    rgb_slop_auroc_all = (
        float(roc_auc_score(slop_label_np[test_idx][base_te_mask].astype(int), rgb_slop_probs_te[base_te_mask]))
        if len(np.unique(slop_label_np[test_idx][base_te_mask].astype(int))) > 1
        else None
    )

    # Unsupervised kNN weighted_0.80 reference on the same test subset.
    rho_w_all = quantile_knn_density(phi_struct_np[test_idx[base_te_mask]], k_neighbors=5)
    rho_s_all = quantile_knn_density(phi_surf_np[test_idx[base_te_mask]], k_neighbors=5)
    unsup_fused = fuse_dual_density(rho_w_all, rho_s_all, mode="weighted", weight_struct=0.80)
    unsup_y_aes = np.isin(groups[test_idx[base_te_mask]], ["aescode_website", "aescode_component"]).astype(int)
    unsup_auroc_aes = float(roc_auc_score(unsup_y_aes, unsup_fused)) if len(np.unique(unsup_y_aes)) > 1 else None

    # 6. Single-head validation sweep.
    abl_head_val = _train_single_head(
        phi_struct_t, phi_surf_t, v_det_t, slop_t, train_idx, slop_train_idx, cb_tr, ss_tr, device,
        lam_orth=0.0, lam_hsic=0.0, lam_cb_inv=0.0, lam_ss_craft=0.0, seed=SEED,
    )
    with torch.no_grad():
        c_va, t_va, s_va, _ = abl_head_val(phi_struct_t, phi_surf_t)
    abl_val_metrics = _evaluate_predictions(
        c_va.cpu().numpy(), np.zeros(len(kept_records)), t_va.cpu().numpy(), s_va.cpu().numpy(),
        v_det_np, slop_label_np, val_idx, cb_va, ss_va, groups,
    )
    print(f"Val baseline (no orth/CF): ratio={abl_val_metrics['disentanglement_ratio']:.3f} craft_auroc={abl_val_metrics['craft_auroc_ge_075']:.3f} ss_c={abl_val_metrics['ss_craft_diff']:.4f} ss_t={abl_val_metrics['ss_taste_dist']:.3f} cb_t={abl_val_metrics['cb_taste_dist']:.3f}")

    sweep_grid = [
        (0.0, 0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5, 2.0),
        (0.0, 0.0, 1.0, 2.0),
        (0.25, 0.0, 1.0, 1.0),
        (0.25, 0.05, 1.0, 1.0),
        (0.25, 0.05, 1.5, 1.0),
        (1.0, 0.05, 1.0, 1.0),
        (1.0, 0.20, 1.5, 1.0),
    ]
    sweep_records = []
    best_cfg = sweep_grid[0]
    best_score = -1.0
    for lam_orth, lam_hsic, lam_cb_inv, lam_ss_craft in sweep_grid:
        head = _train_single_head(
            phi_struct_t, phi_surf_t, v_det_t, slop_t, train_idx, slop_train_idx, cb_tr, ss_tr, device,
            lam_orth=lam_orth, lam_hsic=lam_hsic, lam_cb_inv=lam_cb_inv, lam_ss_craft=lam_ss_craft, seed=SEED,
        )
        with torch.no_grad():
            c_p, t_p, s_p, _ = head(phi_struct_t, phi_surf_t)
        m_va = _evaluate_predictions(
            c_p.cpu().numpy(), np.zeros(len(kept_records)), t_p.cpu().numpy(), s_p.cpu().numpy(),
            v_det_np, slop_label_np, val_idx, cb_va, ss_va, groups,
        )
        feasible = (
            (m_va["craft_auroc_ge_075"] or 0.0) >= (abl_val_metrics["craft_auroc_ge_075"] or 0.0) - 0.02
            and (m_va["ss_craft_diff"] or 1.0) <= 0.05
            and (m_va["ss_taste_dist"] or 0.0) >= 0.65
        )
        entry = {
            "config": {"lam_orth": lam_orth, "lam_hsic": lam_hsic, "lam_cb_inv": lam_cb_inv, "lam_ss_craft": lam_ss_craft},
            "feasible": bool(feasible),
            "metrics_val": _strip_private(m_va),
        }
        sweep_records.append(entry)
        print(
            f"  sweep orth={lam_orth:4.2f} hsic={lam_hsic:4.2f} cb={lam_cb_inv:3.1f} | "
            f"ratio={m_va['disentanglement_ratio']:.3f} feasible={str(feasible):5s} "
            f"c_auroc={m_va['craft_auroc_ge_075']:.3f} ss_c={m_va['ss_craft_diff']:.4f} "
            f"ss_t={m_va['ss_taste_dist']:.3f} cb_t={m_va['cb_taste_dist']:.3f}"
        )
        score = m_va["disentanglement_ratio"] if feasible else (0.5 * m_va["disentanglement_ratio"] - 10.0)
        if score > best_score:
            best_score = score
            best_cfg = (lam_orth, lam_hsic, lam_cb_inv, lam_ss_craft)

    print(f"Selected winning config from val: orth={best_cfg[0]}, hsic={best_cfg[1]}, cb_inv={best_cfg[2]}, ss_craft={best_cfg[3]}")

    # 7. Final K=5 ensembles evaluated ONCE on untouched held-out test split.
    ens_abl = PlanishUIEnsemble(phi_struct_np.shape[1], phi_surf_np.shape[1], n_members=5, hidden_dim=64, taste_dim=32).to(device)
    ens_full = PlanishUIEnsemble(phi_struct_np.shape[1], phi_surf_np.shape[1], n_members=5, hidden_dim=64, taste_dim=32).to(device)
    for member_idx in range(5):
        ens_abl.members[member_idx] = _train_single_head(
            phi_struct_t, phi_surf_t, v_det_t, slop_t, train_idx, slop_train_idx, cb_tr, ss_tr, device,
            lam_orth=0.0, lam_hsic=0.0, lam_cb_inv=0.0, lam_ss_craft=0.0, seed=SEED + member_idx,
        )
        ens_full.members[member_idx] = _train_single_head(
            phi_struct_t, phi_surf_t, v_det_t, slop_t, train_idx, slop_train_idx, cb_tr, ss_tr, device,
            lam_orth=best_cfg[0], lam_hsic=best_cfg[1], lam_cb_inv=best_cfg[2], lam_ss_craft=best_cfg[3], seed=SEED + member_idx,
        )

    # Measure inference latency (GPU + CPU).
    ens_full.eval()
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu = time.perf_counter()
        for _ in range(20):
            ens_full.predict(phi_struct_t[test_idx], phi_surf_t[test_idx])
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms_per_page = 1000.0 * (time.perf_counter() - t_gpu) / (20.0 * len(test_idx))

        c_abl, std_abl, t_abl, s_abl = ens_abl.predict(phi_struct_t, phi_surf_t)
        c_full, std_full, t_full, s_full = ens_full.predict(phi_struct_t, phi_surf_t)

    abl_test = _evaluate_predictions(
        c_abl.cpu().numpy(), std_abl.cpu().numpy(), t_abl.cpu().numpy(), s_abl.cpu().numpy(),
        v_det_np, slop_label_np, test_idx, cb_te, ss_te, groups,
    )
    full_test = _evaluate_predictions(
        c_full.cpu().numpy(), std_full.cpu().numpy(), t_full.cpu().numpy(), s_full.cpu().numpy(),
        v_det_np, slop_label_np, test_idx, cb_te, ss_te, groups,
    )

    # Paired Wilcoxon tests on held-out counterfactual pairs.
    wilcoxon_cb = float(wilcoxon(full_test["_raw_cb_t_dists"], abl_test["_raw_cb_t_dists"]).pvalue) if len(cb_te) >= 5 else None
    wilcoxon_ss_craft = float(wilcoxon(full_test["_raw_ss_c_diffs"], abl_test["_raw_ss_c_diffs"]).pvalue) if len(ss_te) >= 5 else None
    wilcoxon_ss_taste = float(wilcoxon(full_test["_raw_ss_t_dists"], abl_test["_raw_ss_t_dists"]).pvalue) if len(ss_te) >= 5 else None

    # Save staged permissive checkpoint (do NOT upload to HF yet!).
    meta = {
        "license": "Apache-2.0 / MIT compatible",
        "training_data": f"AesCode-358K (n=120) + calibration (n=12) + verified DOM CF (cb={len(valid_cb)}, ss={len(valid_ss)})",
        "struct_backbone": DINO_MODEL,
        "surf_backbone": SIGLIP_MODEL,
        "winning_config": {"lam_orth": best_cfg[0], "lam_hsic": best_cfg[1], "lam_cb_inv": best_cfg[2], "lam_ss_craft": best_cfg[3]},
        "test_craft_mae": full_test["craft_mae"],
        "test_craft_auroc": full_test["craft_auroc_ge_075"],
        "test_disentanglement_ratio": full_test["disentanglement_ratio"],
        "test_slop_auroc_within_aes": full_test["slop_auroc_within_aes"],
    }
    save_ensemble_safetensors(ens_full, CKPT_OUT, metadata=meta)

    output = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "clean_parents": len(clean_parents),
        "total_attempted": len(all_items),
        "total_rendered_non_blank": len(kept_records),
        "errors": errors,
        "blanks": blanks,
        "valid_counterfactual_yield": {"craft_break": len(valid_cb), "style_shift": len(valid_ss)},
        "split": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "cb_train": len(cb_tr),
            "cb_val": len(cb_va),
            "cb_test": len(cb_te),
            "ss_train": len(ss_tr),
            "ss_val": len(ss_va),
            "ss_test": len(ss_te),
        },
        "winning_config": {"lam_orth": best_cfg[0], "lam_hsic": best_cfg[1], "lam_cb_inv": best_cfg[2], "lam_ss_craft": best_cfg[3]},
        "val_baseline": _strip_private(abl_val_metrics),
        "val_sweep": sweep_records,
        "test_ablation_no_orth_no_cf": _strip_private(abl_test),
        "test_planish_tuned_orth_cf": _strip_private(full_test),
        "slop_baselines_test": {
            "rgb_siglip_supervised_all": rgb_slop_auroc_all,
            "rgb_siglip_supervised_within_aes": rgb_slop_auroc_within,
            "unsupervised_knn_weighted_080_aes_vs_clean": unsup_auroc_aes,
        },
        "paired_wilcoxon_p": {
            "cb_taste_drift_full_vs_abl": wilcoxon_cb,
            "ss_craft_diff_full_vs_abl": wilcoxon_ss_craft,
            "ss_taste_dist_full_vs_abl": wilcoxon_ss_taste,
        },
        "latency_gpu_ms_per_page": gpu_ms_per_page,
        "local_checkpoint": {
            "path": "data/artifacts/planish_ui_permissive.safetensors",
            "bytes": int(CKPT_OUT.stat().st_size),
            "hf_uploaded": False,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Phase 2A Held-Out Test Verdict ===")
    print("Ablation:", json.dumps(output["test_ablation_no_orth_no_cf"], indent=2))
    print("Planish FULL (tuned):", json.dumps(output["test_planish_tuned_orth_cf"], indent=2))
    print("Slop baselines:", json.dumps(output["slop_baselines_test"], indent=2))
    print("Paired Wilcoxon p:", json.dumps(output["paired_wilcoxon_p"], indent=2))
    print(f"GPU latency: {gpu_ms_per_page:.4f} ms/page | Checkpoint: {CKPT_OUT.stat().st_size} bytes")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
