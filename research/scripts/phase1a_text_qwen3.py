"""Phase 1A: Upgrade text branch to Qwen3-Embedding-0.6B + Prototype-Anchored Residual SPL.

Uses official left-padding + last-token pooling (`1_Pooling/config.json`) on RTX 3060 CUDA.
Evaluates:
- Part A: All 3 Personalized-RewardBench splits (2,830 pairs), raw + w_cons-orthogonalized.
- Part B: Exact same PRISM 16,434 pairs / 1,388 users / 209 unseen test users split,
  comparing consensus_plus_prototype against Prototype-Anchored Residual Unit-Sphere SPL
  (`z_u = norm(mean(D_u) + gamma_res * g_psi(D_u))`).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.scoring import craft_matched_swap_weight

PRB_DIR = REPO_ROOT / "data" / "prb"
PRISM_PATH = REPO_ROOT / "data" / "prism" / "utterances.jsonl"
PRB_CACHE = PRB_DIR / "qwen3_06b_all3.npz"
PRISM_CACHE = REPO_ROOT / "data" / "prism" / "qwen3_06b_prism.npz"
REF_05C = REPO_ROOT / "research" / "results" / "pilot05c_ablation_fixes.json"
OUT_PATH = REPO_ROOT / "research" / "results" / "phase1a_text_qwen3.json"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
SEED = 42


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"device=cuda gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")
        return device
    print(f"WARNING: device=cpu torch={torch.__version__}")
    return torch.device("cpu")


def _wilson_ci(correct: int, total: int, z_score: float = 1.959964) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    prop = correct / total
    denom = 1.0 + (z_score**2) / total
    center = (prop + (z_score**2) / (2.0 * total)) / denom
    half_width = (
        z_score * np.sqrt((prop * (1.0 - prop) + (z_score**2) / (4.0 * total)) / total) / denom
    )
    return [float(max(0.0, center - half_width)), float(min(1.0, center + half_width))]


def _exact_mcnemar(preds_a: np.ndarray, preds_b: np.ndarray) -> dict[str, float | int]:
    a_only = int(np.sum((preds_a == 1) & (preds_b == 0)))
    b_only = int(np.sum((preds_a == 0) & (preds_b == 1)))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def _summarize(correct_vec: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
    hits = int(np.sum(correct_vec))
    total = int(len(correct_vec))
    out: dict[str, object] = {
        "accuracy": float(hits / total) if total else 0.0,
        "hits": hits,
        "total": total,
        "wilson_95_ci": _wilson_ci(hits, total),
    }
    if extra:
        out.update(extra)
    return out


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


@torch.no_grad()
def _encode_qwen3_unique(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: torch.device,
    batch_size: int = 24,
    max_length: int = 384,
) -> np.ndarray:
    unique_texts: list[str] = []
    text_to_index: dict[str, int] = {}
    inverse = np.empty(len(texts), dtype=np.int32)
    for pos, text in enumerate(texts):
        mapped = text_to_index.get(text)
        if mapped is None:
            mapped = len(unique_texts)
            text_to_index[text] = mapped
            unique_texts.append(text)
        inverse[pos] = mapped

    # Sort by length for minimal padding waste on RTX 3060.
    order = np.argsort([len(item) for item in unique_texts])
    dim = int(model.config.hidden_size)
    output_matrix = np.empty((len(unique_texts), dim), dtype=np.float32)
    print(f"Encoding {len(unique_texts)} unique texts (from {len(texts)}) with {MODEL_NAME}...")

    use_amp = device.type == "cuda"
    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        batch_texts = [unique_texts[int(index)] for index in batch_indices]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(**encoded)
            pooled = _last_token_pool(outputs.last_hidden_state, encoded["attention_mask"]).float()
            normalized = functional.normalize(pooled, p=2, dim=1)
        output_matrix[batch_indices] = normalized.cpu().numpy().astype(np.float32)
        if (start // batch_size) % 200 == 0 and start > 0:
            print(f"  progress {start}/{len(order)}")
    return output_matrix[inverse]


def _profile_to_text(profile_items: object) -> str:
    if profile_items is None:
        return ""
    parts: list[str] = []
    for entry in profile_items:
        if isinstance(entry, dict):
            cat = str(entry.get("category", "")).strip()
            snippet = str(entry.get("text", "")).strip()
            if snippet:
                parts.append(f"[{cat}] {snippet[:320]}")
    return "\n".join(parts[:6])


def _rubric_to_text(rubric_items: object) -> str:
    if rubric_items is None:
        return ""
    parts: list[str] = []
    for entry in rubric_items:
        if isinstance(entry, dict):
            aspect = str(entry.get("aspect", "")).strip()
            reason = str(entry.get("reason", "")).strip()
            if aspect or reason:
                parts.append(f"{aspect}: {reason[:220]}")
    return " | ".join(parts)


class ResidualProfileProbe(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.user_proj = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

    def forward(self, profile_vec: torch.Tensor, delta_vec: torch.Tensor) -> torch.Tensor:
        user_latent = self.user_proj(profile_vec)
        delta_latent = self.delta_proj(delta_vec)
        return torch.sum(user_latent * delta_latent, dim=-1) / np.sqrt(user_latent.shape[-1])


class PrototypeAnchoredResidualSPL(nn.Module):
    """z_u = norm(mean(D_u) + g_psi(D_u)) with zero-initialized residual adapter."""

    def __init__(self, dim: int, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.res_proj_1 = nn.Linear(dim, hidden, bias=False)
        self.res_proj_2 = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        # Zero-init final residual layer so training begins cleanly at the linear prototype.
        nn.init.zeros_(self.res_proj_2.weight)
        self.alpha = nn.Parameter(torch.tensor(6.0))
        self.res_gate = nn.Parameter(torch.tensor(0.25))

    def encode_user(self, support_deltas: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        if weights is None:
            proto = torch.mean(support_deltas, dim=0)
            res_items = self.res_proj_2(self.dropout(torch.tanh(self.res_proj_1(support_deltas))))
            res_pool = torch.mean(res_items, dim=0)
        else:
            denom = torch.sum(weights) + 1e-6
            proto = torch.sum(support_deltas * weights.unsqueeze(-1), dim=0) / denom
            res_items = self.res_proj_2(self.dropout(torch.tanh(self.res_proj_1(support_deltas))))
            res_pool = torch.sum(res_items * weights.unsqueeze(-1), dim=0) / denom
        combined = proto + self.res_gate * res_pool
        return functional.normalize(combined, p=2, dim=0, eps=1e-6)

    def score_query(self, user_unit: torch.Tensor, query_deltas: torch.Tensor) -> torch.Tensor:
        return self.alpha * (query_deltas @ user_unit)


def _run_prb_part_a(tokenizer: AutoTokenizer, model: AutoModel, device: torch.device) -> dict[str, object]:
    print("\n================ PART A: PRB ALL-3 WITH QWEN3-EMBEDDING-0.6B ================")
    split_files = [
        ("Art_and_Entertainment", PRB_DIR / "art_entertainment.parquet"),
        ("Lifestyle_and_Personal_Development", PRB_DIR / "lifestyle.parquet"),
        ("Society_and_Culture", PRB_DIR / "society.parquet"),
    ]
    frames = []
    for split_name, path in split_files:
        part = pd.read_parquet(path)
        part["__split_name__"] = split_name
        frames.append(part)
    full_frame = pd.concat(frames, ignore_index=True)

    if PRB_CACHE.exists():
        print(f"Loading cached {PRB_CACHE}")
        cached = np.load(PRB_CACHE)
        emb_profile, emb_chosen, emb_rejected, emb_rubric = (
            cached["profile"],
            cached["chosen"],
            cached["rejected"],
            cached["rubric"],
        )
    else:
        emb_profile = _encode_qwen3_unique([_profile_to_text(item) for item in full_frame["profile"]], tokenizer, model, device, batch_size=24)
        emb_chosen = _encode_qwen3_unique([str(item) for item in full_frame["chosen"]], tokenizer, model, device, batch_size=24)
        emb_rejected = _encode_qwen3_unique([str(item) for item in full_frame["rejected"]], tokenizer, model, device, batch_size=24)
        emb_rubric = _encode_qwen3_unique([_rubric_to_text(item) for item in full_frame["rubric_aspects"]], tokenizer, model, device, batch_size=24, max_length=256)
        np.savez_compressed(PRB_CACHE, profile=emb_profile, chosen=emb_chosen, rejected=emb_rejected, rubric=emb_rubric)

    def _audit(label: str, sub_df: pd.DataFrame, p_emb: np.ndarray, c_emb: np.ndarray, r_emb: np.ndarray, b_emb: np.ndarray) -> dict[str, object]:
        keys = sub_df["profile"].apply(lambda items: hashlib.sha1(_profile_to_text(items).encode("utf-8")).hexdigest())
        uniq = [str(item) for item in keys.unique().tolist()]
        tr_k, tmp_k = train_test_split(uniq, test_size=0.30, random_state=SEED)
        va_k, te_k = train_test_split(tmp_k, test_size=0.50, random_state=SEED)
        tr_m, va_m, te_m = keys.isin(tr_k).to_numpy(), keys.isin(va_k).to_numpy(), keys.isin(te_k).to_numpy()
        delta = c_emb - r_emb
        rng = np.random.default_rng(SEED)
        signs_tr = rng.choice([-1.0, 1.0], size=int(tr_m.sum()))
        clf = LogisticRegression(max_iter=500, fit_intercept=False, random_state=SEED)
        clf.fit(delta[tr_m] * signs_tr[:, None], (signs_tr > 0).astype(int))
        w_cons = clf.coef_[0].astype(np.float32)
        cons_preds = ((delta[te_m] @ w_cons) > 0.0).astype(int)
        zs_preds = (np.sum(p_emb[te_m] * c_emb[te_m], axis=1) > np.sum(p_emb[te_m] * r_emb[te_m], axis=1)).astype(int)
        ora_preds = (np.sum(b_emb[te_m] * c_emb[te_m], axis=1) > np.sum(b_emb[te_m] * r_emb[te_m], axis=1)).astype(int)

        w_unit = w_cons / (np.linalg.norm(w_cons) + 1e-8)
        delta_orth = delta - np.outer(delta @ w_unit, w_unit)
        torch.manual_seed(SEED)
        probe = ResidualProfileProbe(dim=p_emb.shape[1], hidden=64, dropout=0.3)
        opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=2e-2)
        u_tr, d_tr = torch.tensor(p_emb[tr_m]), torch.tensor(delta_orth[tr_m])
        u_va, d_va = torch.tensor(p_emb[va_m]), torch.tensor(delta_orth[va_m])
        u_te, d_te = torch.tensor(p_emb[te_m]), torch.tensor(delta_orth[te_m])
        best_val = -1.0
        best_state = None
        for epoch in range(80):
            probe.train()
            opt.zero_grad()
            signs = torch.where(torch.rand(len(d_tr)) > 0.5, 1.0, -1.0)
            loss = functional.binary_cross_entropy_with_logits(probe(u_tr, d_tr * signs.unsqueeze(-1)), (signs > 0).float())
            loss.backward()
            opt.step()
            if (epoch + 1) % 5 == 0:
                probe.eval()
                with torch.no_grad():
                    v_acc = float(torch.mean((probe(u_va, d_va) > 0.0).float()).item())
                    if v_acc > best_val:
                        best_val = v_acc
                        best_state = {key: tensor.clone() for key, tensor in probe.state_dict().items()}
        if best_state is not None:
            probe.load_state_dict(best_state)
        probe.eval()
        with torch.no_grad():
            orth_preds = (probe(u_te, d_te).numpy() > 0.0).astype(int)

        print(
            f"  [{label:34s}] cons={np.mean(cons_preds):.3f} zs={np.mean(zs_preds):.3f} "
            f"orth={np.mean(orth_preds):.3f} oracle={np.mean(ora_preds):.3f}"
        )
        return {
            "global_consensus_no_profile": _summarize(cons_preds),
            "zero_shot_profile_cosine": _summarize(zs_preds),
            "orth_residual_profile_probe": _summarize(orth_preds, {"val_acc": best_val}),
            "oracle_rubric_cosine": _summarize(ora_preds),
            "mcnemar_orth_vs_50": float(binomtest(int(np.sum(orth_preds)), len(orth_preds), 0.5).pvalue),
        }

    out: dict[str, object] = {}
    for split_name, _ in split_files:
        mask = (full_frame["__split_name__"] == split_name).to_numpy()
        out[split_name] = _audit(split_name, full_frame.loc[mask].reset_index(drop=True), emb_profile[mask], emb_chosen[mask], emb_rejected[mask], emb_rubric[mask])
    out["POOLED_ALL3"] = _audit("POOLED_ALL3", full_frame.reset_index(drop=True), emb_profile, emb_chosen, emb_rejected, emb_rubric)
    return out


def _build_prism_pairs(max_pairs_per_user: int = 12) -> pd.DataFrame:
    turn_groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    with PRISM_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            key = (str(record["user_id"]), str(record["conversation_id"]), int(record["turn"]))
            turn_groups.setdefault(key, []).append(record)
    pairs_by_user: dict[str, list[dict[str, object]]] = {}
    for (user_id, conv_id, turn_num), items in turn_groups.items():
        if len(items) < 2:
            continue
        chosen_list = [item for item in items if item.get("if_chosen") is True]
        rejected_list = [item for item in items if item.get("if_chosen") is not True]
        if not chosen_list or not rejected_list:
            continue
        chosen_score = chosen_list[0].get("score")
        chosen_text = str(chosen_list[0].get("model_response", "")).strip()
        if chosen_score is None or not chosen_text:
            continue
        for other in rejected_list:
            other_score = other.get("score")
            other_text = str(other.get("model_response", "")).strip()
            if other_score is None or not other_text or chosen_score <= other_score:
                continue
            pairs_by_user.setdefault(user_id, []).append(
                {
                    "user_id": user_id,
                    "conv_id": conv_id,
                    "turn": turn_num,
                    "score_gap": float(chosen_score - other_score),
                    "chosen": chosen_text,
                    "rejected": other_text,
                }
            )
    rng = np.random.default_rng(SEED)
    filtered: list[dict[str, object]] = []
    for user_id in sorted(pairs_by_user.keys()):
        user_pairs = pairs_by_user[user_id]
        if len(user_pairs) < 4:
            continue
        user_pairs.sort(key=lambda item: (str(item["conv_id"]), int(item["turn"]), -float(item["score_gap"])))
        if len(user_pairs) > max_pairs_per_user:
            keep = sorted(rng.choice(len(user_pairs), size=max_pairs_per_user, replace=False).tolist())
            user_pairs = [user_pairs[pos] for pos in keep]
        filtered.extend(user_pairs)
    return pd.DataFrame(filtered)


def _train_residual_spl(
    bundles_tr: list[dict[str, torch.Tensor]],
    bundles_va: list[dict[str, torch.Tensor]],
    bundles_te: list[dict[str, torch.Tensor]],
    dim: int,
    device: torch.device,
    *,
    craft_matched: bool,
    epochs: int = 35,
    lr: float = 1e-3,
) -> tuple[np.ndarray, float, dict[str, float]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = PrototypeAnchoredResidualSPL(dim=dim, hidden=128, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    rng = np.random.default_rng(SEED)
    best_val = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(bundles_tr))
        for start in range(0, len(order), 64):
            batch_ids = order[start : start + 64]
            optimizer.zero_grad()
            bt_losses = []
            mirror_losses = []
            z_pos_batch = []
            for user_idx in batch_ids:
                bundle = bundles_tr[int(user_idx)]
                sup_w = bundle["sup_cm_weight"] if craft_matched else None
                z_pos = model.encode_user(bundle["sup_delta"], sup_w)
                z_neg = model.encode_user(-bundle["sup_delta"], sup_w)
                z_pos_batch.append(z_pos)

                logits_pos = bundle["qry_cons"] + model.score_query(z_pos, bundle["qry_delta"])
                logits_neg = (-bundle["qry_cons"]) + model.score_query(z_neg, -bundle["qry_delta"])
                bt_pos = functional.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
                bt_neg = functional.binary_cross_entropy_with_logits(logits_neg, torch.zeros_like(logits_neg))
                bt_losses.append(0.5 * (bt_pos + bt_neg))

                w_scale = torch.mean(sup_w) if sup_w is not None else 1.0
                mirror_losses.append(w_scale * (1.0 + torch.sum(z_pos * z_neg)))

            z_stack = torch.stack(z_pos_batch, dim=0)
            per_dim_std = torch.sqrt(torch.var(z_stack, dim=0) + 1e-6)
            var_loss = torch.mean(torch.relu(0.025 - per_dim_std))
            loss = torch.stack(bt_losses).mean() + 0.15 * torch.stack(mirror_losses).mean() + 0.25 * var_loss
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            hits = 0
            total = 0
            with torch.no_grad():
                for bundle in bundles_va:
                    sup_w = bundle["sup_cm_weight"] if craft_matched else None
                    z_u = model.encode_user(bundle["sup_delta"], sup_w)
                    scores = bundle["qry_cons"] + model.score_query(z_u, bundle["qry_delta"])
                    hits += int(torch.sum(scores > 0.0).item())
                    total += int(len(scores))
            val_acc = hits / max(1, total)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds = []
    latents = []
    flip_hits = 0
    flip_total = 0
    with torch.no_grad():
        for bundle in bundles_te:
            sup_w = bundle["sup_cm_weight"] if craft_matched else None
            z_pos = model.encode_user(bundle["sup_delta"], sup_w)
            z_neg = model.encode_user(-bundle["sup_delta"], sup_w)
            resid_pos = model.score_query(z_pos, bundle["qry_delta"])
            resid_neg = model.score_query(z_neg, bundle["qry_delta"])
            test_preds.append(((bundle["qry_cons"] + resid_pos) > 0.0).cpu().numpy().astype(int))
            latents.append(z_pos.cpu().numpy())
            flip_hits += int(torch.sum((resid_pos * resid_neg) < 0.0).item())
            flip_total += int(len(resid_pos))

    latent_mat = np.vstack(latents)
    sim = latent_mat @ latent_mat.T
    off_diag = sim[~np.eye(len(latent_mat), dtype=bool)]
    diagnostics = {
        "user_latent_mean_std": float(np.mean(np.std(latent_mat, axis=0))),
        "user_latent_mean_offdiag_cos": float(np.mean(off_diag)),
        "counter_support_resid_flip_rate": float(flip_hits / max(1, flip_total)),
        "learned_alpha": float(model.alpha.item()),
        "learned_res_gate": float(model.res_gate.item()),
    }
    return np.concatenate(test_preds), float(best_val), diagnostics


def _run_prism_part_b(tokenizer: AutoTokenizer, model: AutoModel, device: torch.device) -> dict[str, object]:
    print("\n================ PART B: PRISM WITH QWEN3-EMBEDDING-0.6B ================")
    pair_df = _build_prism_pairs(max_pairs_per_user=12)
    unique_users = sorted(pair_df["user_id"].unique().tolist())

    if PRISM_CACHE.exists():
        print(f"Loading cached {PRISM_CACHE}")
        cached = np.load(PRISM_CACHE)
        emb_chosen, emb_rejected = cached["chosen"], cached["rejected"]
    else:
        emb_chosen = _encode_qwen3_unique(pair_df["chosen"].tolist(), tokenizer, model, device, batch_size=24)
        emb_rejected = _encode_qwen3_unique(pair_df["rejected"].tolist(), tokenizer, model, device, batch_size=24)
        np.savez_compressed(PRISM_CACHE, chosen=emb_chosen, rejected=emb_rejected)

    delta_all = (emb_chosen - emb_rejected).astype(np.float32)
    train_users, temp_users = train_test_split(unique_users, test_size=0.30, random_state=SEED)
    val_users, test_users = train_test_split(temp_users, test_size=0.50, random_state=SEED)

    train_indices = np.where(pair_df["user_id"].isin(set(train_users)).to_numpy())[0]
    rng = np.random.default_rng(SEED)
    signs_tr = rng.choice([-1.0, 1.0], size=len(train_indices))
    clf = LogisticRegression(max_iter=500, fit_intercept=False, random_state=SEED)
    clf.fit(delta_all[train_indices] * signs_tr[:, None], (signs_tr > 0).astype(int))
    w_cons = clf.coef_[0].astype(np.float32)
    all_cons = delta_all @ w_cons
    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_cons, -30.0, 30.0)))
    all_cm_w = craft_matched_swap_weight(all_probs, 1.0 - all_probs, alpha_cm=3.0).astype(np.float32)

    def _bundles(users: list[str]) -> list[dict[str, torch.Tensor]]:
        out = []
        for user_id in users:
            indices = np.where((pair_df["user_id"] == user_id).to_numpy())[0]
            split_k = max(2, len(indices) // 2)
            sup_idx, qry_idx = indices[:split_k], indices[split_k:]
            if len(qry_idx) == 0:
                continue
            out.append(
                {
                    "sup_delta": torch.tensor(delta_all[sup_idx], dtype=torch.float32, device=device),
                    "qry_delta": torch.tensor(delta_all[qry_idx], dtype=torch.float32, device=device),
                    "qry_cons": torch.tensor(all_cons[qry_idx], dtype=torch.float32, device=device),
                    "sup_cm_weight": torch.tensor(all_cm_w[sup_idx], dtype=torch.float32, device=device),
                    "qry_abs_cons": np.abs(all_cons[qry_idx]),
                }
            )
        return out

    bundles_tr, bundles_va, bundles_te = _bundles(train_users), _bundles(val_users), _bundles(test_users)
    gap_median = float(np.median(np.concatenate([bundle["qry_abs_cons"] for bundle in bundles_va])))
    test_cons = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_te])
    high_gap_mask = np.abs(test_cons) >= gap_median
    contested_mask = ~high_gap_mask

    proto_va = np.concatenate([(bundle["qry_delta"] @ functional.normalize(bundle["sup_delta"].mean(dim=0), dim=0)).cpu().numpy() for bundle in bundles_va])
    cons_va = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_va])
    proto_te = np.concatenate([(bundle["qry_delta"] @ functional.normalize(bundle["sup_delta"].mean(dim=0), dim=0)).cpu().numpy() for bundle in bundles_te])

    best_alpha = 0.0
    best_blend_va = -1.0
    for alpha in np.linspace(0.0, 12.0, 49):
        acc = float(np.mean((cons_va + alpha * proto_va) > 0.0))
        if acc > best_blend_va:
            best_blend_va = acc
            best_alpha = float(alpha)

    preds_cons = (test_cons > 0.0).astype(int)
    preds_proto = (proto_te > 0.0).astype(int)
    preds_blend = ((test_cons + best_alpha * proto_te) > 0.0).astype(int)

    preds_res_raw, val_raw, diag_raw = _train_residual_spl(bundles_tr, bundles_va, bundles_te, delta_all.shape[1], device, craft_matched=False)
    preds_res_cm, val_cm, diag_cm = _train_residual_spl(bundles_tr, bundles_va, bundles_te, delta_all.shape[1], device, craft_matched=True)

    ref_05c = json.loads(REF_05C.read_text(encoding="utf-8"))["part1_unit_sphere_spl_prism"]["methods"]["consensus_plus_prototype"]

    def _pack(preds: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
        payload = _summarize(preds, extra)
        payload["high_craft_gap"] = _summarize(preds[high_gap_mask])
        payload["craft_matched_contested"] = _summarize(preds[contested_mask])
        return payload

    methods = {
        "global_consensus_no_user": _pack(preds_cons),
        "zero_shot_support_prototype": _pack(preds_proto),
        "consensus_plus_prototype": _pack(preds_blend, {"val_alpha": best_alpha, "val_acc": best_blend_va}),
        "residual_spl_raw": _pack(preds_res_raw, {"val_acc": val_raw, "diagnostics": diag_raw}),
        "residual_spl_craft_matched": _pack(preds_res_cm, {"val_acc": val_cm, "diagnostics": diag_cm}),
        "ref_bge_small_cons_plus_proto": {
            "accuracy": ref_05c["accuracy"],
            "high_craft_gap": ref_05c["high_craft_gap"],
            "craft_matched_contested": ref_05c["craft_matched_contested"],
        },
    }
    for name, stats in methods.items():
        print(
            f"  {name:34s}: all={stats['accuracy']:.4f} "
            f"high_gap={stats['high_craft_gap']['accuracy']:.4f} "
            f"contested={stats['craft_matched_contested']['accuracy']:.4f}"
        )
    print("  residual_spl_raw diag:", json.dumps(diag_raw))
    print("  residual_spl_cm  diag:", json.dumps(diag_cm))
    mcnemar = {
        "res_raw_vs_consensus": _exact_mcnemar(preds_res_raw, preds_cons),
        "res_cm_vs_consensus": _exact_mcnemar(preds_res_cm, preds_cons),
        "res_cm_vs_blend": _exact_mcnemar(preds_res_cm, preds_blend),
        "blend_vs_consensus": _exact_mcnemar(preds_blend, preds_cons),
    }
    print("  McNemar:", json.dumps(mcnemar, indent=2))
    return {"n_test_queries": int(len(test_cons)), "methods": methods, "mcnemar": mcnemar}


def main() -> None:
    device = _get_device()
    need_model = (not PRB_CACHE.exists()) or (not PRISM_CACHE.exists())
    tokenizer = None
    model = None
    if need_model:
        print(f"Loading {MODEL_NAME} on {device} (left padding, last-token pooling)...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device)
        model.eval()
    part_a = _run_prb_part_a(tokenizer, model, device)
    part_b = _run_prism_part_b(tokenizer, model, device)
    if model is not None:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output = {
        "embedding_model": MODEL_NAME,
        "pooling": "last_token_left_pad",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "part_a_prb_all3": part_a,
        "part_b_prism_residual_spl": part_b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
