"""UI deterministic craft scoring and dual-view perceptual feature helpers.

Extracts:
1. V_det(x) from `loupe` JSON findings (deterministic Chromium layout/contrast checks).
2. Wireframe/grayscale structural image view for DINOv2 layout-skeleton encoding.
3. Palette/OKLCH-like surface moments (Lab/LCH lightness, chroma, hue spread, saturation).
4. Simple HTML DOM structure counts (tag ratios, inline grid/flex hints, heading ratios).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SEVERITY_PENALTIES = {
    "critical": 0.30,
    "error": 0.22,
    "high": 0.22,
    "medium": 0.12,
    "warning": 0.08,
    "low": 0.05,
    "info": 0.02,
}


def compute_loupe_vdet(loupe_payload: dict[str, object]) -> dict[str, object]:
    """Convert raw `loupe --format json` payload into deterministic craft score V_det in [0, 1].

    Separates hard `findings` (full severity penalties; structural/contrast rules
    set `hard_fail=True`) from advisory `warnings` (capped at 0.02 each, 0.06 total,
    never triggering `hard_fail`).
    """
    findings, warnings = _collect_findings_and_warnings(loupe_payload)
    total_penalty = 0.0
    finding_counts: dict[str, int] = {}
    warning_counts: dict[str, int] = {}
    hard_fail = False

    for finding in findings:
        severity = str(finding.get("severity", "warning")).lower()
        code = str(
            finding.get(
                "kind",
                finding.get("code", finding.get("rule", finding.get("type", "unknown"))),
            )
        ).lower()
        finding_counts[code] = finding_counts.get(code, 0) + 1
        penalty = SEVERITY_PENALTIES.get(severity, 0.08)
        if any(token in code for token in ("overlap", "overflow", "clip", "contrast", "hidden-behind")):
            penalty = max(penalty, 0.18)
            hard_fail = True
        elif any(token in code for token in ("sibling-size", "asymmetric-sibling", "misalign")):
            penalty = max(penalty, 0.12)
        total_penalty += penalty

    warning_penalty = 0.0
    for warning in warnings:
        code = str(
            warning.get(
                "kind",
                warning.get("code", warning.get("rule", warning.get("type", "unknown"))),
            )
        ).lower()
        warning_counts[code] = warning_counts.get(code, 0) + 1
        warning_penalty += 0.02
    warning_penalty = min(warning_penalty, 0.06)
    total_penalty += warning_penalty

    v_det = float(max(0.0, np.exp(-total_penalty)))
    passed = (len(findings) == 0) or (not hard_fail and v_det >= 0.85)
    return {
        "v_det": v_det,
        "n_findings": int(len(findings)),
        "n_warnings": int(len(warnings)),
        "warning_penalty": float(warning_penalty),
        "total_penalty": float(total_penalty),
        "hard_fail": bool(hard_fail),
        "passed": bool(passed),
        "category_counts": finding_counts,
        "finding_counts": finding_counts,
        "warning_counts": warning_counts,
    }


def _deduplicate_items(items: list[dict[str, object]]) -> list[dict[str, object]]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, object]] = []
    for item in items:
        key = (
            str(item.get("kind", item.get("code", item.get("rule", item.get("type", ""))))),
            str(item.get("selector", item.get("target", ""))),
            str(item.get("message", item.get("detail", ""))),
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _collect_findings_and_warnings(
    payload: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Locate findings and warnings separately across `loupe` JSON output variants."""
    raw_findings: list[dict[str, object]] = []
    raw_warnings: list[dict[str, object]] = []

    if isinstance(payload.get("findings"), list):
        raw_findings.extend(item for item in payload["findings"] if isinstance(item, dict))
    if isinstance(payload.get("issues"), list):
        raw_findings.extend(item for item in payload["issues"] if isinstance(item, dict))
    if isinstance(payload.get("warnings"), list):
        raw_warnings.extend(item for item in payload["warnings"] if isinstance(item, dict))
    if isinstance(payload.get("base"), dict):
        sub_findings, sub_warnings = _collect_findings_and_warnings(payload["base"])
        raw_findings.extend(sub_findings)
        raw_warnings.extend(sub_warnings)
    for container_key in ("results", "viewports", "states"):
        children = payload.get(container_key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    sub_findings, sub_warnings = _collect_findings_and_warnings(child)
                    raw_findings.extend(sub_findings)
                    raw_warnings.extend(sub_warnings)
    return _deduplicate_items(raw_findings), _deduplicate_items(raw_warnings)


def fuse_dual_density(
    rho_struct: np.ndarray | float,
    rho_surf: np.ndarray | float,
    *,
    mode: str = "weighted",
    weight_struct: float = 0.65,
) -> np.ndarray:
    """Fuse structural and surface density scores into [0, 1].

    Modes:
    - "weighted": weight_struct * rho_struct + (1 - weight_struct) * rho_surf
    - "max": elementwise max (baseline from Pilot 0C/0.5B)
    - "geometric": weighted geometric mean
    """
    struct_arr = np.clip(np.asarray(rho_struct, dtype=np.float64), 0.0, 1.0)
    surf_arr = np.clip(np.asarray(rho_surf, dtype=np.float64), 0.0, 1.0)
    weight_surf = 1.0 - weight_struct
    if mode == "weighted":
        return np.clip(weight_struct * struct_arr + weight_surf * surf_arr, 0.0, 1.0)
    if mode == "max":
        return np.maximum(struct_arr, surf_arr)
    if mode == "geometric":
        safe_struct = np.maximum(struct_arr, 1e-6)
        safe_surf = np.maximum(surf_arr, 1e-6)
        return np.clip((safe_struct**weight_struct) * (safe_surf**weight_surf), 0.0, 1.0)
    raise ValueError(f"Unknown fusion mode: {mode}")


def make_wireframe_view(image: Image.Image) -> Image.Image:
    """Strip color and subject texture into a grayscale edge+blurred structural image."""
    gray = ImageOps.grayscale(image).resize((384, 216), Image.Resampling.BILINEAR)
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=2.2))
    edges = blurred.filter(ImageFilter.FIND_EDGES)
    # Blend soft luminance blocks with edge skeleton to preserve grid/card structure.
    block_arr = np.asarray(blurred, dtype=np.float32)
    edge_arr = np.asarray(edges, dtype=np.float32)
    combined = np.clip(0.55 * block_arr + 0.90 * edge_arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(combined, mode="L").convert("RGB")


def extract_palette_moments(image: Image.Image) -> np.ndarray:
    """Extract compact RGB/HSV surface moments summarizing color/contrast aesthetic."""
    small = image.convert("RGB").resize((128, 72), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0

    # Relative luminance proxy for lightness mean/std and high-contrast fraction.
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    chromatic = sat > 0.20
    hue_mean = float(np.mean(hue[chromatic])) if np.any(chromatic) else 0.0
    hue_std = float(np.std(hue[chromatic])) if np.any(chromatic) else 0.0
    # Circular hue concentration (mean resultant length) in [0, 1].
    if np.any(chromatic):
        angles = 2.0 * np.pi * hue[chromatic]
        hue_conc = float(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))))
    else:
        hue_conc = 0.0

    moments = np.array(
        [
            float(np.mean(lum)),
            float(np.std(lum)),
            float(np.mean(sat)),
            float(np.std(sat)),
            float(np.mean(sat > 0.45)),
            hue_mean,
            hue_std,
            hue_conc,
            float(np.mean(rgb[:, :, 0])),
            float(np.mean(rgb[:, :, 1])),
            float(np.mean(rgb[:, :, 2])),
            float(np.percentile(lum, 90) - np.percentile(lum, 10)),
        ],
        dtype=np.float32,
    )
    return moments


def extract_html_structural_stats(html_path: Path) -> np.ndarray:
    """Extract lightweight structural signals directly from single-file HTML."""
    text = html_path.read_text(encoding="utf-8", errors="replace").lower()
    card_count = len(re.findall(r'class="[^"]*card[^"]*"', text))
    badge_count = len(re.findall(r'class="[^"]*(?:badge|pill)[^"]*"', text))
    has_gradient = 1.0 if "linear-gradient" in text or "radial-gradient" in text else 0.0
    col_3_grid = 1.0 if "repeat(3" in text or "grid-template-columns: 1fr 1fr 1fr" in text else 0.0
    centered_hero = 1.0 if "text-align: center" in text or "text-align:center" in text else 0.0
    button_count = len(re.findall(r"<button\b|class=\"[^\"]*btn", text))
    heading_count = len(re.findall(r"<h[1-3]\b", text))
    table_count = len(re.findall(r"<table\b", text))
    border_radius_values = [float(radius) for radius in re.findall(r"border-radius:\s*(\d+)px", text)]
    mean_radius = float(np.mean(border_radius_values)) / 32.0 if border_radius_values else 0.0
    has_sidebar = 1.0 if ("aside" in text or "sidebar" in text) else 0.0
    return np.array(
        [
            min(card_count / 6.0, 1.0),
            min(badge_count / 6.0, 1.0),
            has_gradient,
            col_3_grid,
            centered_hero,
            min(button_count / 6.0, 1.0),
            min(heading_count / 10.0, 1.0),
            min(table_count / 2.0, 1.0),
            min(mean_radius, 1.0),
            has_sidebar,
        ],
        dtype=np.float32,
    )


def quantile_knn_density(embeddings: np.ndarray, k_neighbors: int = 3) -> np.ndarray:
    """Compute normalized cosine kNN density proxy in [0, 1] via leave-one-out similarity."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    unit = embeddings / norms
    sim = unit @ unit.T
    np.fill_diagonal(sim, -1.0)
    k_use = min(k_neighbors, max(1, len(embeddings) - 1))
    top_k = np.sort(sim, axis=1)[:, -k_use:]
    raw_density = np.mean(top_k, axis=1)
    # Rank-normalize across the sample pool to [0, 1] (quantile normalization).
    order = np.argsort(np.argsort(raw_density))
    return (order / max(1, len(embeddings) - 1)).astype(np.float64)
