"""Phase 2D: Frozen CB-whitened pluralistic + Fisher `SS/CB` basis with `taste_refine` residual.

Freezes `PlanishUIHead.taste_proj` to an exact shared train-only orthonormal hybrid basis
on the `phi_surf` block:
  - First `k_taste` dims: CB-whitened (`gamma_cb=500`) pluralistic human taste (`w_cons`
    + 10 evaluator `w_u` + `w_webdev` + residual PCA).
  - Last `k_fisher` dims: generalized Fisher eigenvectors maximizing `SS_train / CB_train`.

Only the compact `taste_refine` residual (2,176 params/member) adapts on top of the frozen
basis with angular preservation and human-block protection, keeping `PlanishUIHead`,
`PlanishUIEnsemble`, and safetensors format 100% backward-compatible.
"""

from __future__ import annotations

import collections
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from scipy.linalg import eigh
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2c_pluralistic_taste as phase2c
from planish.model import (
    PlanishUIEnsemble,
    load_ensemble_safetensors,
    save_ensemble_safetensors,
)

ACTIVE_CKPT = phase2c.ACTIVE_CKPT
EXP_CKPT = REPO_ROOT / "data" / "artifacts" / "planish_ui_phase2d_exp.safetensors"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase2d_frozen_basis_residual.json"

SEED = phase2c.SEED
TASTE_DIM = phase2c.TASTE_DIM
HIDDEN_DIM = phase2c.HIDDEN_DIM
NUM_MEMBERS = phase2c.NUM_MEMBERS


def _build_hybrid_frozen_basis(
    p2a_phi_surf: np.ndarray,
    cb_train_pairs: list[tuple[int, int]],
    ss_train_pairs: list[tuple[int, int]],
    taste_phi_surf: np.ndarray,
    taste_pairs: list[tuple[int, int, str, str, str]],
    taste_train_indices: np.ndarray,
    webdev_phi_surf: np.ndarray,
    webdev_winners: np.ndarray,
    webdev_train_indices: np.ndarray,
    *,
    struct_dim: int,
    k_taste: int,
    k_fisher: int,
    beta_fisher: float,
    gamma_cb: float = 500.0,
    use_pluralistic: bool = True,
    ridge_c: float = 0.005,
) -> np.ndarray:
    """Construct strictly train-only `(32, struct_dim + surf_dim)` frozen `taste_proj` matrix."""
    if k_taste + k_fisher != TASTE_DIM:
        raise ValueError(f"k_taste + k_fisher must equal {TASTE_DIM}, got {k_taste} + {k_fisher}")
    surf_dim = int(p2a_phi_surf.shape[1])

    deltas_cb = np.vstack([p2a_phi_surf[src] - p2a_phi_surf[dst] for src, dst in cb_train_pairs])
    deltas_ss = np.vstack([p2a_phi_surf[src] - p2a_phi_surf[dst] for src, dst in ss_train_pairs])
    sigma_cb = (deltas_cb.T @ deltas_cb) / float(len(deltas_cb))
    sigma_ss = (deltas_ss.T @ deltas_ss) / float(len(deltas_ss))

    # Generalized Fisher eigenvectors maximizing v^T sigma_ss v / v^T (sigma_cb + reg*I) v.
    fisher_vals, fisher_vecs = eigh(sigma_ss, sigma_cb + 1e-3 * np.eye(surf_dim))
    fisher_order = np.argsort(fisher_vals)[::-1][:k_fisher]
    fisher_block = fisher_vecs[:, fisher_order].T
    fisher_block = fisher_block / (np.linalg.norm(fisher_block, axis=1, keepdims=True) + 1e-8)

    # Soft CB-whitening matrix for the human pluralistic taste block.
    cb_eigvals, cb_eigvecs = np.linalg.eigh(sigma_cb)
    inv_sqrt = 1.0 / np.sqrt(1.0 + gamma_cb * np.maximum(cb_eigvals, 0.0))
    whitener = (cb_eigvecs * inv_sqrt) @ cb_eigvecs.T

    taste_surf_w = taste_phi_surf @ whitener
    webdev_surf_w = webdev_phi_surf @ whitener

    deltas_taste_w = np.vstack(
        [taste_surf_w[taste_pairs[pos][0]] - taste_surf_w[taste_pairs[pos][1]] for pos in taste_train_indices]
    )
    directions: list[np.ndarray] = [phase2c._fit_bt_vector(deltas_taste_w, reg_c=ridge_c)]

    if use_pluralistic:
        eval_deltas_map: dict[str, list[np.ndarray]] = collections.defaultdict(list)
        for row_idx, pair_idx in enumerate(taste_train_indices):
            eval_id = taste_pairs[pair_idx][2]
            eval_deltas_map[eval_id].append(deltas_taste_w[row_idx])
        for eval_id in sorted(eval_deltas_map.keys()):
            stacked = np.vstack(eval_deltas_map[eval_id])
            directions.append(phase2c._fit_bt_vector(stacked, reg_c=ridge_c))

    if len(webdev_train_indices) > 0:
        deltas_webdev_w = np.vstack(
            [
                (
                    webdev_surf_w[2 * int(pos)] - webdev_surf_w[2 * int(pos) + 1]
                    if webdev_winners[pos] == 1
                    else webdev_surf_w[2 * int(pos) + 1] - webdev_surf_w[2 * int(pos)]
                )
                for pos in webdev_train_indices
            ]
        )
        directions.append(phase2c._fit_bt_vector(deltas_webdev_w, reg_c=0.05))

    basis_sup_t, _ = np.linalg.qr(np.vstack(directions).T)
    basis_sup = basis_sup_t.T

    taste_train_imgs = sorted(
        {taste_pairs[pos][0] for pos in taste_train_indices}
        | {taste_pairs[pos][1] for pos in taste_train_indices}
    )
    webdev_train_imgs = sorted(
        {2 * int(pos) for pos in webdev_train_indices}
        | {2 * int(pos) + 1 for pos in webdev_train_indices}
    )
    bank_chunks = [taste_surf_w[taste_train_imgs]]
    if webdev_train_imgs:
        bank_chunks.append(webdev_surf_w[webdev_train_imgs])
    surf_train_bank = np.vstack(bank_chunks)

    residual_bank = surf_train_bank - (surf_train_bank @ basis_sup.T) @ basis_sup
    remaining_dims = k_taste - int(basis_sup.shape[0])
    pca = PCA(n_components=remaining_dims, random_state=SEED)
    pca.fit(residual_bank)

    taste_basis_t, _ = np.linalg.qr(np.vstack([basis_sup, pca.components_]).T)
    taste_basis = taste_basis_t.T[:k_taste]

    # Fold whitener back into the raw phi_surf coordinate frame.
    w_taste = taste_basis @ whitener
    w_taste = w_taste / (np.linalg.norm(w_taste, axis=1, keepdims=True) + 1e-8)

    w_surf = np.vstack([w_taste, beta_fisher * fisher_block])
    w_frozen = np.zeros((TASTE_DIM, struct_dim + surf_dim), dtype=np.float32)
    w_frozen[:, struct_dim:] = w_surf.astype(np.float32)
    return w_frozen


def _train_frozen_basis_ensemble(
    phase2a_tensors: dict[str, object],
    webdev_tensors: dict[str, object],
    taste_tensors: dict[str, object],
    num_evaluators: int,
    w_frozen: np.ndarray,
    device: torch.device,
    *,
    k_taste: int,
    lam_preserve: float,
    cb_weight: float,
    ss_weight: float,
    delta_human_reg: float,
    lam_taste: float = 0.25,
    lam_webdev: float = 0.20,
    temperature: float = 2.5,
    use_pluralistic: bool = True,
    epochs: int = 220,
    taste_batch_size: int = 512,
    seed: int = SEED,
) -> tuple[PlanishUIEnsemble, dict[str, object]]:
    """Freeze `taste_proj` to `w_frozen` and train Craft/Slop + compact `taste_refine` residual."""
    struct_dim = int(phase2a_tensors["phi_struct"].shape[1])
    surf_dim = int(phase2a_tensors["phi_surf"].shape[1])
    w_frozen_tensor = torch.tensor(w_frozen, dtype=torch.float32, device=device)

    ensemble = PlanishUIEnsemble(
        struct_dim=struct_dim,
        surf_dim=surf_dim,
        n_members=NUM_MEMBERS,
        hidden_dim=HIDDEN_DIM,
        taste_dim=TASTE_DIM,
        dropout=0.15,
    ).to(device)
    craft_slop_params: list[nn.Parameter] = []
    refine_params: list[nn.Parameter] = []

    for member_index in range(NUM_MEMBERS):
        torch.manual_seed(seed + member_index)
        head = ensemble.members[member_index]
        for layer in head.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        with torch.no_grad():
            head.taste_proj.weight.copy_(w_frozen_tensor)
            head.taste_refine[3].weight.mul_(0.05)
            head.taste_refine[3].bias.zero_()
        head.taste_proj.weight.requires_grad_(False)

        craft_slop_params.extend(head.craft_proj.parameters())
        craft_slop_params.extend(head.craft_head.parameters())
        craft_slop_params.extend(head.slop_head.parameters())
        refine_params.extend(head.taste_refine.parameters())

    torch.manual_seed(seed)
    shared_pref_vec = nn.Parameter(torch.randn(TASTE_DIM, device=device) * 0.05)
    delta_pref_raw = nn.Parameter(torch.randn(num_evaluators, TASTE_DIM, device=device) * 0.05)
    web_pref_vec = nn.Parameter(torch.randn(TASTE_DIM, device=device) * 0.05)

    refine_params.extend([shared_pref_vec, web_pref_vec])
    if use_pluralistic:
        refine_params.append(delta_pref_raw)

    optimizer = torch.optim.AdamW(
        [
            {"params": craft_slop_params, "lr": 2e-3, "weight_decay": 1e-2},
            {"params": refine_params, "lr": 2e-3, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    p2a_struct = phase2a_tensors["phi_struct"]
    p2a_surf = phase2a_tensors["phi_surf"]
    p2a_v_det = phase2a_tensors["v_det"]
    p2a_slop = phase2a_tensors["slop_labels"]
    p2a_train_idx_np = phase2a_tensors["train_idx_np"]
    slop_train_idx = phase2a_tensors["slop_train_idx"]
    cb_src = phase2a_tensors["cb_src"]
    cb_dst = phase2a_tensors["cb_dst"]
    ss_src = phase2a_tensors["ss_src"]
    ss_dst = phase2a_tensors["ss_dst"]

    member_craft_subsets: list[torch.Tensor] = []
    subset_size = max(1, int(round(0.92 * len(p2a_train_idx_np))))
    for member_index in range(NUM_MEMBERS):
        rng_member = np.random.default_rng(seed + member_index)
        picked = rng_member.choice(p2a_train_idx_np, size=subset_size, replace=False)
        member_craft_subsets.append(torch.tensor(picked, dtype=torch.long, device=device))

    wd_struct = webdev_tensors["phi_struct"]
    wd_surf = webdev_tensors["phi_surf"]
    wd_win_idx = webdev_tensors["win_idx"]
    wd_lose_idx = webdev_tensors["lose_idx"]

    ts_struct = taste_tensors["phi_struct"]
    ts_surf = taste_tensors["phi_surf"]
    ts_win_all = taste_tensors["win_idx"]
    ts_lose_all = taste_tensors["lose_idx"]
    ts_eval_all = taste_tensors["eval_idx"]
    taste_count = int(len(ts_win_all))
    batch_gen = np.random.default_rng(seed)

    # Precompute frozen linear projections once per dataset (exact speed boost, zero grad).
    with torch.no_grad():
        wd_raw_win = functional.linear(torch.cat([wd_struct[wd_win_idx], wd_surf[wd_win_idx]], dim=-1), w_frozen_tensor)
        wd_raw_lose = functional.linear(torch.cat([wd_struct[wd_lose_idx], wd_surf[wd_lose_idx]], dim=-1), w_frozen_tensor)
        wd_unit_win = functional.normalize(wd_raw_win, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
        wd_unit_lose = functional.normalize(wd_raw_lose, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword

        ts_combined_all = torch.cat([ts_struct, ts_surf], dim=-1)
        ts_raw_all = functional.linear(ts_combined_all, w_frozen_tensor)
        ts_unit_all = functional.normalize(ts_raw_all, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword

    last_stats = {"ts_bt": 0.0, "wd_bt": 0.0, "ts_preserve": 0.0, "cb_inv": 0.0, "ss_sep": 0.0}
    for _ in range(epochs):
        ensemble.train()
        optimizer.zero_grad()

        delta_centered = delta_pref_raw - delta_pref_raw.mean(dim=0, keepdim=True)
        if use_pluralistic:
            evaluator_weights = shared_pref_vec.unsqueeze(0) + delta_centered
        else:
            evaluator_weights = shared_pref_vec.unsqueeze(0).expand(num_evaluators, TASTE_DIM)

        total_loss = shared_pref_vec.new_tensor(0.0)
        acc_ts_bt = 0.0
        acc_wd_bt = 0.0
        acc_ts_preserve = 0.0
        acc_cb_inv = 0.0
        acc_ss_sep = 0.0

        for member_index in range(NUM_MEMBERS):
            head = ensemble.members[member_index]
            craft_subset = member_craft_subsets[member_index]

            craft_pred, _, _, _ = head(p2a_struct[craft_subset], p2a_surf[craft_subset])
            craft_loss = functional.binary_cross_entropy(
                torch.clamp(craft_pred, 1e-5, 1.0 - 1e-5),
                p2a_v_det[craft_subset],
            )
            _, _, slop_pred, _ = head(p2a_struct[slop_train_idx], p2a_surf[slop_train_idx])
            slop_loss = functional.binary_cross_entropy(
                torch.clamp(slop_pred, 1e-5, 1.0 - 1e-5),
                p2a_slop[slop_train_idx],
            )

            ss_c_src, ss_t_src, _, _ = head(p2a_struct[ss_src], p2a_surf[ss_src])
            ss_c_dst, ss_t_dst, _, _ = head(p2a_struct[ss_dst], p2a_surf[ss_dst])
            ss_sep = torch.mean(torch.relu(torch.sum(ss_t_src * ss_t_dst, dim=-1)) ** 2)
            ss_craft_inv = torch.mean((ss_c_src - ss_c_dst) ** 2)

            _, cb_t_src, _, _ = head(p2a_struct[cb_src], p2a_surf[cb_src])
            _, cb_t_dst, _, _ = head(p2a_struct[cb_dst], p2a_surf[cb_dst])
            cb_taste_inv = torch.mean(1.0 - torch.sum(cb_t_src * cb_t_dst, dim=-1))

            # Subspace-protected WebDev refinement.
            wd_delta_win = head.taste_refine(wd_raw_win)
            wd_delta_lose = head.taste_refine(wd_raw_lose)
            wd_t_win = functional.normalize(wd_raw_win + wd_delta_win, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            wd_t_lose = functional.normalize(wd_raw_lose + wd_delta_lose, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            wd_preserve = 0.5 * (
                torch.mean(1.0 - torch.sum(wd_t_win * wd_unit_win, dim=-1))
                + torch.mean(1.0 - torch.sum(wd_t_lose * wd_unit_lose, dim=-1))
            )
            wd_human_reg = 0.5 * (
                torch.mean(wd_delta_win[:, :k_taste] ** 2)
                + torch.mean(wd_delta_lose[:, :k_taste] ** 2)
            )
            wd_logits = torch.sum((wd_t_win - wd_t_lose) * web_pref_vec.unsqueeze(0), dim=-1) * temperature
            wd_bt = functional.softplus(-wd_logits).mean()

            # Subspace-protected TASTE pluralistic refinement.
            pick_size = min(taste_batch_size, taste_count)
            picked_np = batch_gen.choice(taste_count, size=pick_size, replace=False)
            picked_t = torch.tensor(picked_np, dtype=torch.long, device=device)
            win_batch = ts_win_all[picked_t]
            lose_batch = ts_lose_all[picked_t]
            eval_batch = ts_eval_all[picked_t]

            ts_r_win = ts_raw_all[win_batch]
            ts_r_lose = ts_raw_all[lose_batch]
            ts_delta_win = head.taste_refine(ts_r_win)
            ts_delta_lose = head.taste_refine(ts_r_lose)
            ts_t_win = functional.normalize(ts_r_win + ts_delta_win, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            ts_t_lose = functional.normalize(ts_r_lose + ts_delta_lose, p=2, dim=-1, eps=1e-6)  # house-lint-disable-line code/no-abbreviated-name -- PyTorch keyword
            ts_preserve = 0.5 * (
                torch.mean(1.0 - torch.sum(ts_t_win * ts_unit_all[win_batch], dim=-1))
                + torch.mean(1.0 - torch.sum(ts_t_lose * ts_unit_all[lose_batch], dim=-1))
            )
            ts_human_reg = 0.5 * (
                torch.mean(ts_delta_win[:, :k_taste] ** 2)
                + torch.mean(ts_delta_lose[:, :k_taste] ** 2)
            )
            batch_weights = evaluator_weights[eval_batch]
            ts_logits = torch.sum((ts_t_win - ts_t_lose) * batch_weights, dim=-1) * temperature
            ts_bt = functional.softplus(-ts_logits).mean()

            member_loss = (
                craft_loss
                + 0.6 * slop_loss
                + 2.0 * ss_craft_inv
                + ss_weight * ss_sep
                + cb_weight * cb_taste_inv
                + lam_preserve * (ts_preserve + wd_preserve)
                + delta_human_reg * (ts_human_reg + wd_human_reg)
                + lam_taste * ts_bt
                + lam_webdev * wd_bt
            )
            total_loss = total_loss + member_loss / float(NUM_MEMBERS)
            acc_ts_bt += float(ts_bt.item()) / float(NUM_MEMBERS)
            acc_wd_bt += float(wd_bt.item()) / float(NUM_MEMBERS)
            acc_ts_preserve += float(ts_preserve.item()) / float(NUM_MEMBERS)
            acc_cb_inv += float(cb_taste_inv.item()) / float(NUM_MEMBERS)
            acc_ss_sep += float(ss_sep.item()) / float(NUM_MEMBERS)

        pref_reg = (
            0.01 * shared_pref_vec.pow(2).mean()
            + 0.01 * web_pref_vec.pow(2).mean()
            + (0.05 * delta_centered.pow(2).mean() if use_pluralistic else 0.0)
        )
        total_loss = total_loss + pref_reg
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        last_stats = {
            "final_taste_bt_loss": acc_ts_bt,
            "final_webdev_bt_loss": acc_wd_bt,
            "final_ts_preserve_dist": acc_ts_preserve,
            "final_cb_taste_dist_train": acc_cb_inv,
            "final_ss_sep_train": acc_ss_sep,
        }

    ensemble.eval()
    return ensemble, last_stats


def _eval_linear_frozen_reference(
    w_frozen: np.ndarray,
    phase2a: dict[str, object],
    webdev: dict[str, object],
    taste: dict[str, object],
) -> dict[str, object]:
    """Measure epoch-0 pure linear `w_frozen` across all 3 benchmarks without `taste_refine`."""
    struct_dim = int(phase2a["phi_struct"].shape[1])
    w_surf = w_frozen[:, struct_dim:]

    def _project_unit(phi_surf: np.ndarray) -> np.ndarray:
        projected = phi_surf @ w_surf.T
        return projected / (np.linalg.norm(projected, axis=1, keepdims=True) + 1e-8)

    p2a_emb = _project_unit(phase2a["phi_surf"])
    cb_dists = [1.0 - float(np.dot(p2a_emb[src], p2a_emb[dst])) for src, dst in phase2a["craft_break_test"]]
    ss_dists = [1.0 - float(np.dot(p2a_emb[src], p2a_emb[dst])) for src, dst in phase2a["style_shift_test"]]
    cb_mean = float(np.mean(cb_dists))
    ss_mean = float(np.mean(ss_dists))

    wd_emb = _project_unit(webdev["phi_surf"])
    wd_res, _ = phase2c._eval_webdev_bt(
        wd_emb, webdev["winners"], webdev["craft_matched"], webdev["train_pairs"], webdev["test_pairs"], reg_c=1.5
    )
    ts_emb = _project_unit(taste["phi_surf"])
    ts_res = phase2c._eval_taste_dual_probes(
        ts_emb, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "w_frozen_linear_epoch0"
    )
    return {
        "p2a_test_cb_taste_dist": cb_mean,
        "p2a_test_ss_taste_dist": ss_mean,
        "p2a_test_disentanglement_ratio": float(ss_mean / (cb_mean + 0.05)),
        "webdev_taste_only": wd_res,
        "taste_strict": phase2c._strip_private(ts_res),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = phase2c._get_device()
    phase2a = phase2c._load_phase2a_state()
    webdev = phase2c._load_webdev_data(device)
    taste = phase2c._load_taste_data(device)
    struct_dim = int(phase2a["phi_struct"].shape[1])

    baseline_ens, _ = load_ensemble_safetensors(ACTIVE_CKPT, device=str(device))
    baseline_ens.eval()
    p2a_baseline_val = phase2c._evaluate_phase2a_metrics(baseline_ens, phase2a, device, split="val")
    p2a_baseline_test = phase2c._evaluate_phase2a_metrics(baseline_ens, phase2a, device, split="test")
    val_min_craft_auroc = min(0.95, float(p2a_baseline_val["craft_auroc_ge_075"]) - 0.015)
    val_min_disentangle = min(7.5, float(p2a_baseline_val["disentanglement_ratio"]) - 0.5)
    print(
        f"Active baseline val: auroc={p2a_baseline_val['craft_auroc_ge_075']:.4f} "
        f"dis={p2a_baseline_val['disentanglement_ratio']:.2f} "
        f"| test: auroc={p2a_baseline_test['craft_auroc_ge_075']:.4f} "
        f"dis={p2a_baseline_test['disentanglement_ratio']:.2f}"
    )

    p2a_tensors = {
        "phi_struct": torch.tensor(phase2a["phi_struct"], dtype=torch.float32, device=device),
        "phi_surf": torch.tensor(phase2a["phi_surf"], dtype=torch.float32, device=device),
        "v_det": torch.tensor(phase2a["v_det"], dtype=torch.float32, device=device),
        "slop_labels": torch.tensor(phase2a["slop_labels"], dtype=torch.float32, device=device),
        "train_idx_np": phase2a["train_idx"],
        "slop_train_idx": torch.tensor(phase2a["slop_train_idx"], dtype=torch.long, device=device),
        "cb_src": torch.tensor([pair[0] for pair in phase2a["craft_break_train"]], dtype=torch.long, device=device),
        "cb_dst": torch.tensor([pair[1] for pair in phase2a["craft_break_train"]], dtype=torch.long, device=device),
        "ss_src": torch.tensor([pair[0] for pair in phase2a["style_shift_train"]], dtype=torch.long, device=device),
        "ss_dst": torch.tensor([pair[1] for pair in phase2a["style_shift_train"]], dtype=torch.long, device=device),
    }
    wd_inner_tensors = phase2c._build_webdev_tensors(webdev, webdev["inner_train_pairs"], device)
    ts_inner_tensors = phase2c._build_taste_tensors(taste, taste["inner_train_idx"], device)
    num_evaluators = len(taste["evaluator_ids"])

    sweep_configs = [
        {"name": "k20_f12_b1.5_p0.5_cb4.0_ss2.0", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.5, "lam_preserve": 0.5, "cb_weight": 4.0, "ss_weight": 2.0, "delta_human_reg": 0.5},
        {"name": "k20_f12_b1.5_p1.0_cb5.0_ss2.5", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.5, "lam_preserve": 1.0, "cb_weight": 5.0, "ss_weight": 2.5, "delta_human_reg": 1.0},
        {"name": "k20_f12_b2.0_p1.0_cb5.0_ss2.5", "k_taste": 20, "k_fisher": 12, "beta_fisher": 2.0, "lam_preserve": 1.0, "cb_weight": 5.0, "ss_weight": 2.5, "delta_human_reg": 1.0},
        {"name": "k24_f8_b1.5_p1.0_cb5.0_ss2.5", "k_taste": 24, "k_fisher": 8, "beta_fisher": 1.5, "lam_preserve": 1.0, "cb_weight": 5.0, "ss_weight": 2.5, "delta_human_reg": 1.0},
        {"name": "k20_f12_b1.5_p2.0_cb6.0_ss3.0", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.5, "lam_preserve": 2.0, "cb_weight": 6.0, "ss_weight": 3.0, "delta_human_reg": 1.5},
        {"name": "k20_f12_b1.0_p0.3_cb5.0_ss2.0", "k_taste": 20, "k_fisher": 12, "beta_fisher": 1.0, "lam_preserve": 0.3, "cb_weight": 5.0, "ss_weight": 2.0, "delta_human_reg": 0.5},
    ]

    basis_cache: dict[tuple[int, int, float], np.ndarray] = {}
    print("\n--- Phase 2D Validation Sweep (6 configs, frozen hybrid basis + taste_refine) ---")
    sweep_results: list[dict[str, object]] = []
    best_entry: dict[str, object] | None = None
    best_score = -1.0

    for config in sweep_configs:
        basis_key = (int(config["k_taste"]), int(config["k_fisher"]), float(config["beta_fisher"]))
        if basis_key not in basis_cache:
            basis_cache[basis_key] = _build_hybrid_frozen_basis(
                phase2a["phi_surf"],
                phase2a["craft_break_train"],
                phase2a["style_shift_train"],
                taste["phi_surf"],
                taste["pairs"],
                taste["inner_train_idx"],
                webdev["phi_surf"],
                webdev["winners"],
                webdev["inner_train_pairs"],
                struct_dim=struct_dim,
                k_taste=basis_key[0],
                k_fisher=basis_key[1],
                beta_fisher=basis_key[2],
                use_pluralistic=True,
            )
        sweep_ens, train_stats = _train_frozen_basis_ensemble(
            p2a_tensors,
            wd_inner_tensors,
            ts_inner_tensors,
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
        p2a_val = phase2c._evaluate_phase2a_metrics(sweep_ens, phase2a, device, split="val")
        guards_ok = (
            float(p2a_val["craft_auroc_ge_075"]) >= val_min_craft_auroc
            and float(p2a_val["disentanglement_ratio"]) >= val_min_disentangle
            and float(p2a_val["slop_auroc_within_aes"]) >= 0.94
            and float(p2a_val["ss_craft_diff"]) <= 0.05
        )
        wd_c_np, wd_taste_np, wd_s_np = phase2c._encode_ensemble_features(
            sweep_ens, wd_inner_tensors["phi_struct"], wd_inner_tensors["phi_surf"]
        )
        wd_feats = np.hstack([wd_taste_np, wd_c_np[:, None], wd_s_np[:, None]])
        wd_val_res, _ = phase2c._eval_webdev_bt(
            wd_feats, webdev["winners"], webdev["craft_matched"], webdev["inner_train_pairs"], webdev["inner_val_pairs"]
        )
        _, ts_taste_np, _ = phase2c._encode_ensemble_features(
            sweep_ens, ts_inner_tensors["phi_struct"], ts_inner_tensors["phi_surf"]
        )
        ts_val_res = phase2c._eval_taste_dual_probes(
            ts_taste_np,
            taste["pairs"],
            taste["inner_train_idx"],
            taste["inner_val_idx"],
            taste["is_contested"],
            f"val:{config['name']}",
            verbose=False,
        )
        score = (
            float(ts_val_res["bt_probe_per_designer_contested_acc"] or 0.0)
            + 0.5 * float(ts_val_res["bt_probe_per_designer_acc"])
            + 0.5 * float(ts_val_res["proto_per_designer_acc"])
            + 0.5 * float(wd_val_res["acc_all"])
        )
        entry = {
            "config": config,
            "val_score": score,
            "val_guards_ok": guards_ok,
            "p2a_val": phase2c._strip_private(p2a_val),
            "webdev_val": wd_val_res,
            "taste_val": {
                "cons": ts_val_res["consensus_acc"],
                "proto": ts_val_res["proto_per_designer_acc"],
                "proto_contested": ts_val_res["proto_per_designer_contested_acc"],
                "bt_probe": ts_val_res["bt_probe_per_designer_acc"],
                "bt_probe_contested": ts_val_res["bt_probe_per_designer_contested_acc"],
            },
            "train_stats": train_stats,
        }
        sweep_results.append(entry)
        print(
            f"  {config['name']}: guards={guards_ok} "
            f"(auroc={p2a_val['craft_auroc_ge_075']:.3f} dis={p2a_val['disentanglement_ratio']:.2f} "
            f"slop={p2a_val['slop_auroc_within_aes']:.3f} ss_c={p2a_val['ss_craft_diff']:.3f}) | "
            f"wd_val={wd_val_res['acc_all']:.3f} | "
            f"bt={ts_val_res['bt_probe_per_designer_acc']:.4f} "
            f"(cont={ts_val_res['bt_probe_per_designer_contested_acc']:.4f}) | "
            f"proto={ts_val_res['proto_per_designer_acc']:.4f} | score={score:.4f}"
        )
        if guards_ok and score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None:
        print("WARNING: No sweep config passed all val guardrails; picking highest val_score for diagnosis.")
        best_entry = max(sweep_results, key=lambda item: float(item["val_score"]))

    best_cfg = best_entry["config"]
    print(f"\nSelected config: {best_cfg['name']} (val_guards_ok={best_entry['val_guards_ok']})")

    # Build full train-only hybrid bases (0% test overlap).
    wd_full_tensors = phase2c._build_webdev_tensors(webdev, webdev["train_pairs"], device)
    ts_full_tensors = phase2c._build_taste_tensors(taste, taste["train_idx"], device)
    w_frozen_plural = _build_hybrid_frozen_basis(
        phase2a["phi_surf"],
        phase2a["craft_break_train"],
        phase2a["style_shift_train"],
        taste["phi_surf"],
        taste["pairs"],
        taste["train_idx"],
        webdev["phi_surf"],
        webdev["winners"],
        webdev["train_pairs"],
        struct_dim=struct_dim,
        k_taste=int(best_cfg["k_taste"]),
        k_fisher=int(best_cfg["k_fisher"]),
        beta_fisher=float(best_cfg["beta_fisher"]),
        use_pluralistic=True,
    )
    w_frozen_single = _build_hybrid_frozen_basis(
        phase2a["phi_surf"],
        phase2a["craft_break_train"],
        phase2a["style_shift_train"],
        taste["phi_surf"],
        taste["pairs"],
        taste["train_idx"],
        webdev["phi_surf"],
        webdev["winners"],
        webdev["train_pairs"],
        struct_dim=struct_dim,
        k_taste=int(best_cfg["k_taste"]),
        k_fisher=int(best_cfg["k_fisher"]),
        beta_fisher=float(best_cfg["beta_fisher"]),
        use_pluralistic=False,
    )

    print("\n--- Epoch-0 Frozen Linear Basis Reference ---")
    linear_ref = _eval_linear_frozen_reference(w_frozen_plural, phase2a, webdev, taste)
    print(f"  Epoch-0 P2A test disentanglement={linear_ref['p2a_test_disentanglement_ratio']:.2f}")

    print("\n--- Training Final Phase 2D Pluralistic Model ---")
    plural_ens, plural_stats = _train_frozen_basis_ensemble(
        p2a_tensors,
        wd_full_tensors,
        ts_full_tensors,
        num_evaluators,
        w_frozen_plural,
        device,
        k_taste=int(best_cfg["k_taste"]),
        lam_preserve=float(best_cfg["lam_preserve"]),
        cb_weight=float(best_cfg["cb_weight"]),
        ss_weight=float(best_cfg["ss_weight"]),
        delta_human_reg=float(best_cfg["delta_human_reg"]),
        use_pluralistic=True,
        epochs=220,
    )
    p2a_plural_test = phase2c._evaluate_phase2a_metrics(plural_ens, phase2a, device, split="test")
    print("Phase 2D pluralistic P2A test:", json.dumps(phase2c._strip_private(p2a_plural_test), indent=2))

    print("\n--- Training Phase 2D Single-Vector Ablation ---")
    single_ens, single_stats = _train_frozen_basis_ensemble(
        p2a_tensors,
        wd_full_tensors,
        ts_full_tensors,
        num_evaluators,
        w_frozen_single,
        device,
        k_taste=int(best_cfg["k_taste"]),
        lam_preserve=float(best_cfg["lam_preserve"]),
        cb_weight=float(best_cfg["cb_weight"]),
        ss_weight=float(best_cfg["ss_weight"]),
        delta_human_reg=float(best_cfg["delta_human_reg"]),
        use_pluralistic=False,
        epochs=220,
    )
    p2a_single_test = phase2c._evaluate_phase2a_metrics(single_ens, phase2a, device, split="test")

    # Scaled WebDev Arena held-out test eval.
    print("\n--- Scaled Arena-WebDev-Preferences Test Eval ---")
    wd_te = webdev["test_pairs"]
    wd_tr = webdev["train_pairs"]
    winners = webdev["winners"]
    cm_all = webdev["craft_matched"]
    cm_te = cm_all[wd_te]
    y_te = winners[wd_te]

    craft_scores_te = webdev["v_det_a"][wd_te] - webdev["v_det_b"][wd_te]
    craft_preds_te = np.where(craft_scores_te > 0.0, 1, np.where(craft_scores_te < 0.0, 0, -1))
    craft_correct_te = np.where(craft_preds_te == -1, False, craft_preds_te == y_te)
    craft_acc_all = float(np.mean(np.where(craft_preds_te == -1, 0.5, (craft_preds_te == y_te).astype(float))))
    craft_acc_cm = (
        float(np.mean(np.where(craft_preds_te[cm_te] == -1, 0.5, (craft_preds_te[cm_te] == y_te[cm_te]).astype(float))))
        if np.any(cm_te)
        else None
    )

    siglip_wd_res, siglip_wd_corr = phase2c._eval_webdev_bt(
        webdev["siglip_rgb"], winners, cm_all, wd_tr, wd_te, reg_c=2.0
    )

    def _eval_ens_wd(ens: PlanishUIEnsemble) -> tuple[dict[str, object], np.ndarray, dict[str, object]]:
        c_np, t_np, s_np = phase2c._encode_ensemble_features(ens, wd_full_tensors["phi_struct"], wd_full_tensors["phi_surf"])
        combined_feats = np.hstack([t_np, c_np[:, None], s_np[:, None]])
        comb_res, comb_corr = phase2c._eval_webdev_bt(combined_feats, winners, cm_all, wd_tr, wd_te, reg_c=1.5)
        taste_only_res, _ = phase2c._eval_webdev_bt(t_np, winners, cm_all, wd_tr, wd_te, reg_c=1.5)
        return comb_res, comb_corr, taste_only_res

    p2a_wd_res, p2a_wd_corr, p2a_wd_taste_only = _eval_ens_wd(baseline_ens)
    plural_wd_res, plural_wd_corr, plural_wd_taste_only = _eval_ens_wd(plural_ens)
    single_wd_res, single_wd_corr, single_wd_taste_only = _eval_ens_wd(single_ens)

    plural_wd_res["mcnemar_vs_craft"] = phase2c._mcnemar_exact(plural_wd_corr, craft_correct_te)
    plural_wd_res["mcnemar_vs_siglip"] = phase2c._mcnemar_exact(plural_wd_corr, siglip_wd_corr)
    plural_wd_res["mcnemar_vs_p2a_frozen"] = phase2c._mcnemar_exact(plural_wd_corr, p2a_wd_corr)
    plural_wd_res["mcnemar_vs_single_vec"] = phase2c._mcnemar_exact(plural_wd_corr, single_wd_corr)
    print(
        f"  webdev test (n={len(wd_te)}, cm={int(np.sum(cm_te))}): "
        f"craft={craft_acc_all:.4f} | siglip={siglip_wd_res['acc_all']:.4f} | "
        f"p2a_frozen={p2a_wd_res['acc_all']:.4f} | single_vec={single_wd_res['acc_all']:.4f} | "
        f"pluralistic={plural_wd_res['acc_all']:.4f} "
        f"(taste_only={plural_wd_taste_only['acc_all']:.4f}, cm={plural_wd_res['acc_craft_matched']})"
    )

    # Strict image-disjoint TASTE held-out test eval.
    print("\n--- Strict Image-Disjoint TASTE Test Eval (0% image overlap) ---")
    _, base_taste_np, _ = phase2c._encode_ensemble_features(baseline_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])
    _, plural_taste_np, _ = phase2c._encode_ensemble_features(plural_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])
    _, single_taste_np, _ = phase2c._encode_ensemble_features(single_ens, ts_full_tensors["phi_struct"], ts_full_tensors["phi_surf"])

    taste_siglip = phase2c._eval_taste_dual_probes(
        taste["siglip_rgb"], taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "raw_siglip_strict"
    )
    taste_p2a = phase2c._eval_taste_dual_probes(
        base_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "phase2a_v2_frozen_strict"
    )
    taste_single = phase2c._eval_taste_dual_probes(
        single_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "v04_single_vec_ablation_strict"
    )
    taste_plural = phase2c._eval_taste_dual_probes(
        plural_taste_np, taste["pairs"], taste["train_idx"], taste["test_idx"], taste["is_contested"], "v04_pluralistic_strict"
    )

    # Honest promotion gate.
    passes_guardrails = phase2c._passes_p2a_guardrails(p2a_plural_test, check_uncertainty=True)
    beats_siglip_bt = (
        float(taste_plural["bt_probe_per_designer_acc"]) > float(taste_siglip["bt_probe_per_designer_acc"])
        and float(taste_plural["bt_probe_per_designer_contested_acc"] or 0.0)
        > float(taste_siglip["bt_probe_per_designer_contested_acc"] or 0.0)
        and float(taste_plural["bt_probe_per_designer_acc"]) > float(taste_plural["consensus_acc"])
        and float(taste_plural["mcnemar_bt_vs_cons"]["p_value"]) < 0.05
    )
    beats_siglip_proto = (
        float(taste_plural["proto_per_designer_acc"]) > float(taste_siglip["proto_per_designer_acc"])
        and float(taste_plural["proto_per_designer_contested_acc"] or 0.0)
        > float(taste_siglip["proto_per_designer_contested_acc"] or 0.0)
        and float(taste_plural["proto_per_designer_acc"]) > float(taste_plural["consensus_acc"])
    )
    beats_craft_webdev = float(plural_wd_res["acc_all"]) > craft_acc_all
    promoted = bool(passes_guardrails and beats_siglip_bt and beats_craft_webdev)

    metadata = {
        "license": "Apache-2.0 / MIT / CC-BY-4.0 compatible",
        "training_data": (
            f"AesCode-358K (n=120) + cal (n=12) + DOM CF (CB=145, SS=150) + "
            f"arena-webdev-preferences ({webdev['n_pairs']} pairs) + "
            f"TASTE (10 pro designers, strict image-disjoint split)"
        ),
        "struct_backbone": phase2c.DINO_MODEL,
        "surf_backbone": phase2c.SIGLIP_MODEL,
        "phase": "2d_frozen_hybrid_basis_residual",
        "promoted_as_active": promoted,
        "selected_config": best_cfg["name"],
        "webdev_test_acc_all": plural_wd_res["acc_all"],
        "taste_strict_bt_probe_acc": taste_plural["bt_probe_per_designer_acc"],
        "taste_strict_proto_acc": taste_plural["proto_per_designer_acc"],
        "p2a_craft_auroc": p2a_plural_test["craft_auroc_ge_075"],
        "p2a_disentanglement_ratio": p2a_plural_test["disentanglement_ratio"],
    }
    save_ensemble_safetensors(plural_ens, EXP_CKPT, metadata=metadata)
    if promoted:
        save_ensemble_safetensors(plural_ens, ACTIVE_CKPT, metadata=metadata)

    output = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "promoted_as_active_checkpoint": promoted,
        "passes_p2a_guardrails": bool(passes_guardrails),
        "beats_siglip_taste_bt": bool(beats_siglip_bt),
        "beats_siglip_taste_proto": bool(beats_siglip_proto),
        "beats_craft_webdev": bool(beats_craft_webdev),
        "saved_exp_checkpoint": str(EXP_CKPT.relative_to(REPO_ROOT)),
        "selected_config": best_cfg,
        "pluralistic_train_stats": plural_stats,
        "single_vec_train_stats": single_stats,
        "embedding_geometry": {
            "phase2a_v2_frozen": phase2c._embedding_geometry_stats(base_taste_np),
            "v04_single_vec_ablation": phase2c._embedding_geometry_stats(single_taste_np),
            "v04_pluralistic": phase2c._embedding_geometry_stats(plural_taste_np),
        },
        "epoch0_linear_reference": linear_ref,
        "validation_sweep": sweep_results,
        "p2a_baseline_v2_val": phase2c._strip_private(p2a_baseline_val),
        "p2a_baseline_v2_test": phase2c._strip_private(p2a_baseline_test),
        "p2a_pluralistic_v04_test": phase2c._strip_private(p2a_plural_test),
        "p2a_single_vec_v04_test": phase2c._strip_private(p2a_single_test),
        "webdev_arena_scaled": {
            "total_pairs": int(webdev["n_pairs"]),
            "train_pairs": int(len(wd_tr)),
            "test_pairs": int(len(wd_te)),
            "test_craft_matched_pairs": int(np.sum(cm_te)),
            "craft_only_vdet": {"acc_all": craft_acc_all, "acc_craft_matched": craft_acc_cm},
            "raw_siglip_bt": siglip_wd_res,
            "phase2a_v2_frozen_bt": p2a_wd_res,
            "phase2a_v2_frozen_taste_only": p2a_wd_taste_only,
            "v04_single_vec_bt": single_wd_res,
            "v04_single_vec_taste_only": single_wd_taste_only,
            "v04_pluralistic_bt": plural_wd_res,
            "v04_pluralistic_taste_only": plural_wd_taste_only,
        },
        "taste_strict_image_disjoint": {
            "total_pairs": int(len(taste["pairs"])),
            "train_pairs": int(len(taste["train_idx"])),
            "test_pairs": int(len(taste["test_idx"])),
            "test_contested_pairs": int(np.sum(taste["is_contested"][taste["test_idx"]])),
            "raw_siglip": phase2c._strip_private(taste_siglip),
            "phase2a_v2_frozen": phase2c._strip_private(taste_p2a),
            "v04_single_vec_ablation": phase2c._strip_private(taste_single),
            "v04_pluralistic": phase2c._strip_private(taste_plural),
            "mcnemar_plural_vs_siglip_bt_probe": phase2c._compare_pair(taste_plural, taste_siglip, "_bt_correct"),
            "mcnemar_plural_vs_siglip_proto": phase2c._compare_pair(taste_plural, taste_siglip, "_proto_correct"),
            "mcnemar_plural_vs_single_bt_probe": phase2c._compare_pair(taste_plural, taste_single, "_bt_correct"),
            "mcnemar_plural_vs_single_proto": phase2c._compare_pair(taste_plural, taste_single, "_proto_correct"),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Phase 2D Summary ===")
    print(
        f"Promoted={promoted} | P2A_guards={passes_guardrails} | "
        f"beats_siglip_bt={beats_siglip_bt} | beats_siglip_proto={beats_siglip_proto} | "
        f"beats_craft_webdev={beats_craft_webdev}"
    )
    print(f"Saved {OUT_PATH} and {EXP_CKPT}")


if __name__ == "__main__":
    main()
