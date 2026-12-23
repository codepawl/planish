"""PyTorch factorized Craft + orthogonal Taste + supervised Slop UI head and ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional


def linear_hsic(features_a: torch.Tensor, features_b: torch.Tensor) -> torch.Tensor:
    """Biased linear-kernel HSIC measuring statistical dependence between two views."""
    batch_size = features_a.shape[0]
    if batch_size < 3:
        return features_a.new_tensor(0.0)
    centered_a = features_a - features_a.mean(dim=0, keepdim=True)
    centered_b = features_b - features_b.mean(dim=0, keepdim=True)
    cross_cov = (centered_a.T @ centered_b) / float(batch_size - 1)
    return torch.sum(cross_cov**2)


class PlanishUIHead(nn.Module):
    """Dual-view factorized head separating Shared Craft, unit-sphere Taste, and Slop.

    Uses explicit linear projection matrices `craft_proj` (W_c) and `taste_proj` (W_t)
    over concatenated normalized `[phi_struct, phi_surf]` so orthogonality
    `||W_c^T W_t||_F^2` and HSIC penalties can be applied directly.
    """

    def __init__(
        self,
        struct_dim: int,
        surf_dim: int,
        *,
        hidden_dim: int = 64,
        taste_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.struct_dim = struct_dim
        self.surf_dim = surf_dim
        self.input_dim = struct_dim + surf_dim
        self.hidden_dim = hidden_dim
        self.taste_dim = taste_dim

        self.craft_proj = nn.Linear(self.input_dim, hidden_dim, bias=False)
        self.taste_proj = nn.Linear(self.input_dim, taste_dim, bias=False)

        self.craft_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.taste_refine = nn.Sequential(
            nn.LayerNorm(taste_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(taste_dim, taste_dim),
        )
        self.slop_head = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        phi_struct: torch.Tensor,
        phi_surf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (craft_prob, taste_unit, slop_prob, craft_latent)."""
        combined = torch.cat([phi_struct, phi_surf], dim=-1)
        craft_latent = self.craft_proj(combined)
        craft_prob = torch.sigmoid(self.craft_head(craft_latent).squeeze(-1))

        raw_taste = self.taste_proj(combined)
        taste_delta = self.taste_refine(raw_taste)
        taste_unit = functional.normalize(raw_taste + taste_delta, p=2, dim=-1, eps=1e-6)

        slop_prob = torch.sigmoid(self.slop_head(combined).squeeze(-1))
        return craft_prob, taste_unit, slop_prob, craft_latent

    def weight_orthogonality_loss(self) -> torch.Tensor:
        """Compute normalized Frobenius norm squared of W_c^T W_t."""
        craft_unit = functional.normalize(self.craft_proj.weight, p=2, dim=1)
        taste_unit = functional.normalize(self.taste_proj.weight, p=2, dim=1)
        cross = craft_unit @ taste_unit.T
        return torch.mean(cross**2)


class PlanishUIEnsemble(nn.Module):
    """Lightweight K-member ensemble outputting Craft mean/std, Taste mean, and Slop mean."""

    def __init__(
        self,
        struct_dim: int,
        surf_dim: int,
        *,
        n_members: int = 5,
        hidden_dim: int = 64,
        taste_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.struct_dim = struct_dim
        self.surf_dim = surf_dim
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.taste_dim = taste_dim
        self.members = nn.ModuleList(
            [
                PlanishUIHead(
                    struct_dim,
                    surf_dim,
                    hidden_dim=hidden_dim,
                    taste_dim=taste_dim,
                    dropout=dropout,
                )
                for _ in range(n_members)
            ]
        )

    def predict(
        self,
        phi_struct: torch.Tensor,
        phi_surf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_craft, std_craft, mean_taste_unit, mean_slop)."""
        crafts = []
        tastes = []
        slops = []
        for member in self.members:
            craft_prob, taste_unit, slop_prob, _ = member(phi_struct, phi_surf)
            crafts.append(craft_prob)
            tastes.append(taste_unit)
            slops.append(slop_prob)
        craft_stack = torch.stack(crafts, dim=0)
        taste_stack = torch.stack(tastes, dim=0)
        slop_stack = torch.stack(slops, dim=0)
        mean_craft = craft_stack.mean(dim=0)
        std_craft = craft_stack.std(dim=0, unbiased=False)
        mean_taste = functional.normalize(taste_stack.mean(dim=0), p=2, dim=-1, eps=1e-6)
        mean_slop = slop_stack.mean(dim=0)
        return mean_craft, std_craft, mean_taste, mean_slop

    def predict_dict(
        self,
        phi_struct: torch.Tensor,
        phi_surf: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Named prediction dictionary convenience wrapper."""
        mean_craft, std_craft, mean_taste, mean_slop = self.predict(phi_struct, phi_surf)
        return {
            "craft_mean": mean_craft,
            "craft_std": std_craft,
            "taste_unit": mean_taste,
            "slop_prob": mean_slop,
        }


def save_ensemble_safetensors(
    ensemble: PlanishUIEnsemble,
    output_path: Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Save ensemble weights and architecture metadata in safetensors format."""
    from safetensors.torch import save_file

    resolved = Path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "struct_dim": str(ensemble.struct_dim),
        "surf_dim": str(ensemble.surf_dim),
        "n_members": str(ensemble.n_members),
        "hidden_dim": str(ensemble.hidden_dim),
        "taste_dim": str(ensemble.taste_dim),
    }
    if metadata:
        meta["extra_json"] = json.dumps(metadata)
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in ensemble.state_dict().items()}
    save_file(state, str(resolved), metadata=meta)
    return resolved


def load_ensemble_safetensors(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[PlanishUIEnsemble, dict[str, str]]:
    """Load `PlanishUIEnsemble` weights and metadata from a safetensors checkpoint."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    resolved = Path(checkpoint_path)
    with safe_open(str(resolved), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata() or {})
    ensemble = PlanishUIEnsemble(
        struct_dim=int(meta["struct_dim"]),
        surf_dim=int(meta["surf_dim"]),
        n_members=int(meta["n_members"]),
        hidden_dim=int(meta["hidden_dim"]),
        taste_dim=int(meta["taste_dim"]),
    )
    tensors = load_file(str(resolved), device=str(device))
    ensemble.load_state_dict(tensors)
    ensemble.to(device)
    ensemble.eval()
    return ensemble, meta
