"""Unit tests for PlanishUIHead, PlanishUIEnsemble, and safetensors round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors")

from planish.model import (
    PlanishUIEnsemble,
    PlanishUIHead,
    linear_hsic,
    load_ensemble_safetensors,
    save_ensemble_safetensors,
)


def test_ui_head_shapes_and_losses() -> None:
    head = PlanishUIHead(struct_dim=16, surf_dim=12, hidden_dim=8, taste_dim=6)
    phi_struct = torch.randn(10, 16)
    phi_surf = torch.randn(10, 12)
    craft_prob, taste_unit, slop_prob, craft_latent = head(phi_struct, phi_surf)
    assert craft_prob.shape == (10,)
    assert taste_unit.shape == (10, 6)
    assert slop_prob.shape == (10,)
    assert craft_latent.shape == (10, 8)
    assert torch.all((craft_prob > 0.0) & (craft_prob < 1.0))
    assert torch.all((slop_prob > 0.0) & (slop_prob < 1.0))
    norms = torch.norm(taste_unit, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones(10), atol=1e-4)
    assert float(head.weight_orthogonality_loss().item()) >= 0.0
    assert float(linear_hsic(craft_latent, taste_unit).item()) >= 0.0


def test_ensemble_safetensors_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ensemble = PlanishUIEnsemble(struct_dim=10, surf_dim=8, n_members=3, hidden_dim=8, taste_dim=4)
    ensemble.eval()
    ckpt_path = tmp_path / "ui_head.safetensors"
    save_ensemble_safetensors(ensemble, ckpt_path, metadata={"license": "MIT"})

    loaded, meta = load_ensemble_safetensors(ckpt_path, device="cpu")
    assert meta["n_members"] == "3"
    phi_struct = torch.randn(5, 10)
    phi_surf = torch.randn(5, 8)
    with torch.no_grad():
        mean_c1, std_c1, taste_1, slop_1 = ensemble.predict(phi_struct, phi_surf)
        mean_c2, std_c2, taste_2, slop_2 = loaded.predict(phi_struct, phi_surf)
        named = loaded.predict_dict(phi_struct, phi_surf)
    assert torch.allclose(mean_c1, mean_c2, atol=1e-5)
    assert torch.allclose(std_c1, std_c2, atol=1e-5)
    assert torch.allclose(taste_1, taste_2, atol=1e-5)
    assert torch.allclose(slop_1, slop_2, atol=1e-5)
    assert torch.allclose(named["slop_prob"], slop_2, atol=1e-5)
    assert torch.all(std_c1 >= 0.0)
