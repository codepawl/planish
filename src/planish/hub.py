"""Hugging Face Hub integration for planish checkpoints and open backbones."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HF_REPO = "codepawl/planish"
OPEN_BACKBONES = {
    "struct": "facebook/dinov2-small",
    "surf": "google/siglip-base-patch16-224",
    "text": "BAAI/bge-small-en-v1.5",
}


@dataclass(frozen=True)
class HubStatus:
    """Resolved Hugging Face repository and backbone availability."""

    repo_id: str
    checkpoint_available: bool
    checkpoint_path: str | None
    backbones: dict[str, str]
    huggingface_hub_installed: bool
    note: str


def get_hf_repo_id() -> str:
    """Return configured HF model repository ID (`PLANISH_HF_REPO` override)."""
    override = os.environ.get("PLANISH_HF_REPO", "").strip()
    return override if override else DEFAULT_HF_REPO


def resolve_checkpoint(filename: str = "planish_head.safetensors", *, allow_download: bool = False) -> HubStatus:
    """Check for a trained `planish` checkpoint on local cache or HF Hub.

    Falls back cleanly to frozen open backbones when no trained checkpoint has
    been published yet or when `huggingface_hub` is not installed.
    """
    repo_id = get_hf_repo_id()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return HubStatus(
            repo_id=repo_id,
            checkpoint_available=False,
            checkpoint_path=None,
            backbones=dict(OPEN_BACKBONES),
            huggingface_hub_installed=False,
            note="Install optional extra `planish[ml]` to enable Hugging Face Hub downloads.",
        )

    try:
        local_only = not allow_download
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=local_only)
        return HubStatus(
            repo_id=repo_id,
            checkpoint_available=True,
            checkpoint_path=path,
            backbones=dict(OPEN_BACKBONES),
            huggingface_hub_installed=True,
            note=f"Loaded checkpoint {filename} from {repo_id}.",
        )
    except Exception:
        return HubStatus(
            repo_id=repo_id,
            checkpoint_available=False,
            checkpoint_path=None,
            backbones=dict(OPEN_BACKBONES),
            huggingface_hub_installed=True,
            note=(
                f"No published checkpoint found yet at {repo_id}/{filename}. "
                "Using calibration catalog + open HF backbones."
            ),
        )
