"""Hugging Face Hub integration for planish checkpoints and open backbones."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pathlib import Path

DEFAULT_HF_REPO = "codepawl/planish"
DEFAULT_CHECKPOINT_NAME = "planish_ui_permissive.safetensors"
HUMAN_TASTE_CHECKPOINT_NAME = "planish_ui_human_taste.safetensors"
OPEN_BACKBONES = {
    "struct": "facebook/dinov2-small",
    "surf": "google/siglip-base-patch16-224",
    "text": "Qwen/Qwen3-Embedding-0.6B",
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


def is_offline_mode() -> bool:
    """Return True when `PLANISH_OFFLINE=1` disables Hugging Face Hub downloads."""
    return os.environ.get("PLANISH_OFFLINE", "").strip() == "1"


def _find_local_checkpoint(filename: str) -> Path | None:
    if filename == HUMAN_TASTE_CHECKPOINT_NAME:
        env_override = os.environ.get("PLANISH_HUMAN_TASTE_CHECKPOINT", "").strip()
    else:
        env_override = os.environ.get("PLANISH_CHECKPOINT", "").strip()
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override).expanduser())
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "data" / "artifacts" / filename)
    candidates.append(Path.home() / ".planish" / "checkpoints" / filename)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_checkpoint(
    filename: str = DEFAULT_CHECKPOINT_NAME,
    *,
    allow_download: bool = False,
) -> HubStatus:
    """Check for a trained `planish` checkpoint locally first, then HF Hub.

    Falls back cleanly to frozen open backbones when no trained checkpoint has
    been published yet or when `huggingface_hub` is not installed.
    """
    repo_id = get_hf_repo_id()
    local_path = _find_local_checkpoint(filename)
    try:
        from huggingface_hub import hf_hub_download
        hub_installed = True
    except ImportError:
        hf_hub_download = None
        hub_installed = False

    if local_path is not None:
        return HubStatus(
            repo_id=repo_id,
            checkpoint_available=True,
            checkpoint_path=str(local_path),
            backbones=dict(OPEN_BACKBONES),
            huggingface_hub_installed=hub_installed,
            note=f"Loaded local checkpoint {local_path.name}.",
        )

    if not hub_installed or hf_hub_download is None:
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
