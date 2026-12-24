"""Lazy-loading runtime scorer wrapping `PlanishUIEnsemble` + DINOv2/SigLIP.

No heavy ML libraries are imported at module import time so core `planish` and
the stdio MCP server continue working in zero-PyTorch environments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from planish.hub import (
    DEFAULT_CHECKPOINT_NAME,
    HUMAN_TASTE_CHECKPOINT_NAME,
    is_offline_mode,
    resolve_checkpoint,
)
from planish.ui_features import (
    extract_html_structural_stats,
    extract_palette_moments,
    make_wireframe_view,
)

DINO_MODEL = "facebook/dinov2-small"
SIGLIP_MODEL = "google/siglip-base-patch16-224"
SIGLIP_SO400M_MODEL = "google/siglip-so400m-patch14-384"
SURF_DIM_TO_SIGLIP = {
    780: SIGLIP_MODEL,
    1164: SIGLIP_SO400M_MODEL,
}


def resolve_siglip_backbone(metadata: dict[str, str], surf_dim: int) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    """Resolve the SigLIP vision backbone ID from checkpoint metadata or `surf_dim`."""
    import json

    extra_raw = metadata.get("extra_json", "")
    if extra_raw:
        try:
            extra = json.loads(extra_raw)
            backbone = str(extra.get("surf_backbone", "")).strip()
            if backbone:
                return backbone
        except json.JSONDecodeError:
            pass
    return SURF_DIM_TO_SIGLIP.get(int(surf_dim), SIGLIP_MODEL)


def _unit_concat(primary: np.ndarray, secondary: np.ndarray, weight: float) -> np.ndarray:
    primary_norm = primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-8)
    secondary_norm = secondary / (np.linalg.norm(secondary, axis=1, keepdims=True) + 1e-8)
    return np.hstack([primary_norm, weight * secondary_norm]).astype(np.float32)


class PlanishUIScorer:
    """Singleton-friendly neural UI scorer with graceful optional-dependency fallback."""

    def __init__(self) -> None:
        self._loaded = False
        self._device: object | None = None
        self._device_name = "cpu"
        self._checkpoint_path: str | None = None
        self._human_taste_checkpoint_path: str | None = None
        self._ensemble: object | None = None
        self._human_taste_ensemble: object | None = None
        self._dino_processor: object | None = None
        self._dino_model: object | None = None
        self._siglip_processor: object | None = None
        self._siglip_model: object | None = None
        self._siglip_model_name: str | None = None
        self._embedding_cache: dict[str, list[float]] = {}
        self.unavailable_reason: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(
        self,
        checkpoint_path: Path | None = None,
        human_taste_checkpoint_path: Path | None = None,
    ) -> bool:
        """Lazily load primary and optional human-taste ensembles plus vision backbones."""
        target_path: Path | None = checkpoint_path
        allow_download = not is_offline_mode()
        if target_path is None:
            status = resolve_checkpoint(DEFAULT_CHECKPOINT_NAME, allow_download=allow_download)
            if not status.checkpoint_available or not status.checkpoint_path:
                self.unavailable_reason = status.note
                return False
            target_path = Path(status.checkpoint_path)

        if not target_path.is_file():
            self.unavailable_reason = f"Checkpoint file not found: {target_path}"
            return False

        human_target: Path | None = None
        if human_taste_checkpoint_path is not None:
            if human_taste_checkpoint_path.is_file():
                human_target = human_taste_checkpoint_path
        elif checkpoint_path is None:
            human_status = resolve_checkpoint(HUMAN_TASTE_CHECKPOINT_NAME, allow_download=allow_download)
            if human_status.checkpoint_available and human_status.checkpoint_path:
                candidate = Path(human_status.checkpoint_path)
                if candidate.is_file():
                    human_target = candidate

        resolved_str = str(target_path.resolve())
        resolved_human_str = str(human_target.resolve()) if human_target is not None else None
        if (
            self._loaded
            and self._checkpoint_path == resolved_str
            and self._human_taste_checkpoint_path == resolved_human_str
        ):
            return True

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            from planish.model import load_ensemble_safetensors
        except ImportError as error:
            self.unavailable_reason = f"Missing ML dependency: {error}"
            return False

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ensemble, primary_meta = load_ensemble_safetensors(target_path, device=str(device))
            ensemble.eval()
            desired_siglip = resolve_siglip_backbone(primary_meta, ensemble.surf_dim)
            human_ensemble: object | None = None
            if human_target is not None:
                human_ensemble, human_meta = load_ensemble_safetensors(human_target, device=str(device))
                human_ensemble.eval()
                human_siglip = resolve_siglip_backbone(human_meta, human_ensemble.surf_dim)
                if human_siglip != desired_siglip or human_ensemble.surf_dim != ensemble.surf_dim:
                    self.unavailable_reason = (
                        f"Human-taste checkpoint backbone ({human_siglip}, surf_dim={human_ensemble.surf_dim}) "
                        f"does not match primary checkpoint ({desired_siglip}, surf_dim={ensemble.surf_dim})."
                    )
                    return False
            if self._dino_model is None:
                self._dino_processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
                self._dino_model = AutoModel.from_pretrained(DINO_MODEL).to(device)
                self._dino_model.eval()
            if self._siglip_model is None or self._siglip_model_name != desired_siglip:
                self._siglip_processor = AutoImageProcessor.from_pretrained(desired_siglip)
                self._siglip_model = AutoModel.from_pretrained(desired_siglip).to(device)
                self._siglip_model.eval()
                self._siglip_model_name = desired_siglip
        except Exception as error:
            self.unavailable_reason = f"Failed to load neural scorer: {error}"
            return False

        self._ensemble = ensemble
        self._human_taste_ensemble = human_ensemble
        self._device = device
        self._device_name = str(device)
        self._checkpoint_path = resolved_str
        self._human_taste_checkpoint_path = resolved_human_str
        self._loaded = True
        self.unavailable_reason = None
        return True

    def score_image(self, png_path: Path, html_path: Path | None = None) -> dict[str, object]:
        """Score a rendered desktop PNG (plus optional HTML source) with the loaded ensemble."""
        if not self._loaded and not self.load():
            raise RuntimeError(self.unavailable_reason or "PlanishUIScorer is not loaded.")

        import torch
        import torch.nn.functional as functional

        with Image.open(png_path) as raw_image:
            rgb_image = raw_image.convert("RGB").copy()

        wire_image = make_wireframe_view(rgb_image)
        palette = extract_palette_moments(rgb_image)[None, :]
        if html_path is not None and html_path.is_file():
            dom_stats = extract_html_structural_stats(html_path)[None, :]
        else:
            dom_stats = np.zeros((1, 10), dtype=np.float32)

        with torch.no_grad():
            dino_inputs = self._dino_processor(images=[wire_image], return_tensors="pt").to(self._device)
            dino_cls = functional.normalize(
                self._dino_model(**dino_inputs).last_hidden_state[:, 0].float(),
                p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch functional.normalize keyword
                dim=1,
            ).cpu().numpy().astype(np.float32)

            siglip_inputs = self._siglip_processor(images=[rgb_image], return_tensors="pt").to(self._device)
            vision_out = self._siglip_model.get_image_features(**siglip_inputs)
            if not isinstance(vision_out, torch.Tensor):
                vision_out = vision_out.pooler_output
            siglip_rgb = functional.normalize(
                vision_out.float(),
                p=2,  # house-lint-disable-line code/no-abbreviated-name -- PyTorch functional.normalize keyword
                dim=1,
            ).cpu().numpy().astype(np.float32)

            phi_struct = _unit_concat(dino_cls, dom_stats, weight=0.75)
            phi_surf = _unit_concat(siglip_rgb, palette, weight=0.35)
            struct_tensor = torch.tensor(phi_struct, dtype=torch.float32, device=self._device)
            surf_tensor = torch.tensor(phi_surf, dtype=torch.float32, device=self._device)
            craft_mean, craft_std, style_taste_mean, slop_mean = self._ensemble.predict(struct_tensor, surf_tensor)
            human_taste_mean = (
                self._human_taste_ensemble.predict(struct_tensor, surf_tensor)[2]
                if self._human_taste_ensemble is not None
                else None
            )

        style_embedding = [float(component) for component in style_taste_mean[0].cpu().numpy().tolist()]
        if human_taste_mean is not None:
            embedding = [float(component) for component in human_taste_mean[0].cpu().numpy().tolist()]
        else:
            embedding = style_embedding
        return {
            "craft_pred": float(craft_mean[0].item()),
            "craft_uncertainty": float(craft_std[0].item()),
            "slop_prob": float(slop_mean[0].item()),
            "taste_embedding": embedding,
            "style_embedding": style_embedding,
            "human_taste_loaded": self._human_taste_ensemble is not None,
            "human_taste_checkpoint_path": self._human_taste_checkpoint_path,
            "device": self._device_name,
            "checkpoint_path": self._checkpoint_path,
            "surf_backbone": self._siglip_model_name or SIGLIP_MODEL,
        }

    def get_cached_taste_embedding(self, png_path: Path, html_path: Path | None = None) -> list[float]:
        """Compute and cache a 32-dim unit taste embedding for reference exemplars."""
        cache_key = f"{png_path.resolve()}::{html_path.resolve() if html_path else ''}"
        if cache_key not in self._embedding_cache:
            result = self.score_image(png_path, html_path=html_path)
            self._embedding_cache[cache_key] = list(result["taste_embedding"])
        return self._embedding_cache[cache_key]


_SCORER_SINGLETON: PlanishUIScorer | None = None


def get_ui_scorer() -> PlanishUIScorer:
    """Return the process-wide lazy `PlanishUIScorer` singleton."""
    global _SCORER_SINGLETON
    if _SCORER_SINGLETON is None:
        _SCORER_SINGLETON = PlanishUIScorer()
    return _SCORER_SINGLETON
