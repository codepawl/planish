"""Pilot 0.5A: Full PRB 3-split shortcut audit + PRISM true multi-pair SPL benchmark.

Part A (Personalized-RewardBench, all 3 splits, 2,830 pairs):
- Measures length_only, global_consensus_no_profile, zero_shot_profile_cosine,
  oracle_rubric_cosine, and lexical cue leaks across Art, Lifestyle, Society.
- Runs a consensus-orthogonal residual test: projects delta onto the orthogonal
  complement of the train-fitted global consensus direction w_cons and checks
  whether a profile-conditioned probe (no global bias) beats 50%.

Part B (PRISM Alignment, true multi-pair per-user preference data):
- Builds within-turn strict preference pairs (chosen vs lower-scored alternative
  from the exact same user turn) for users with >= 4 pairs.
- Strict unseen-user split (70% train / 15% val / 15% test users).
- Each user's pairs split into support set D_u (first half) and query set Q_u.
- Compares 7 methods overall and stratified by High-Craft-Gap vs Craft-Matched
  (|s_cons| above vs below validation median).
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
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planish.scoring import craft_matched_swap_weight

PRB_DIR = REPO_ROOT / "planish" / "data" / "prb"
PRISM_PATH = REPO_ROOT / "planish" / "data" / "prism" / "utterances.jsonl"
PRISM_CACHE = REPO_ROOT / "planish" / "data" / "prism" / "bge_small_prism.npz"
PRB_CACHE = PRB_DIR / "bge_small_all3.npz"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot05a_text_prism.json"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
SEED = 42


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"device=cuda gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")
        return device
    print(f"WARNING: device=cpu torch={torch.__version__} (CUDA unavailable)")
    return torch.device("cpu")


def _wilson_ci(correct: int, total: int, z_score: float = 1.959964) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    proportion = correct / total
    denom = 1.0 + (z_score**2) / total
    center = (proportion + (z_score**2) / (2.0 * total)) / denom
    half_width = (
        z_score
        * np.sqrt((proportion * (1.0 - proportion) + (z_score**2) / (4.0 * total)) / total)
        / denom
    )
    return [float(max(0.0, center - half_width)), float(min(1.0, center + half_width))]


def _exact_mcnemar(preds_a: np.ndarray, preds_b: np.ndarray) -> dict[str, float | int]:
    a_only = int(np.sum((preds_a == 1) & (preds_b == 0)))
    b_only = int(np.sum((preds_a == 0) & (preds_b == 1)))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def _summarize_acc(correct_vec: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
    hits = int(np.sum(correct_vec))
    total = int(len(correct_vec))
    entry: dict[str, object] = {
        "accuracy": float(hits / total) if total else 0.0,
        "hits": hits,
        "total": total,
        "wilson_95_ci": _wilson_ci(hits, total),
    }
    if extra:
        entry.update(extra)
    return entry


@torch.no_grad()
def _encode_unique_texts(
    texts: list[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 384,
) -> np.ndarray:
    """Deduplicate identical texts before encoding for speed on RTX 3060."""
    unique_texts: list[str] = []
    text_to_index: dict[str, int] = {}
    inverse_indices = np.empty(len(texts), dtype=np.int32)
    for position, text in enumerate(texts):
        mapped = text_to_index.get(text)
        if mapped is None:
            mapped = len(unique_texts)
            text_to_index[text] = mapped
            unique_texts.append(text)
        inverse_indices[position] = mapped

    print(f"Encoding {len(unique_texts)} unique texts (from {len(texts)} total) with {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    for start in range(0, len(unique_texts), batch_size):
        batch = unique_texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(**encoded)
            pooled = outputs.last_hidden_state[:, 0].float()
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        chunks.append(normalized.cpu().numpy().astype(np.float32))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    unique_matrix = np.vstack(chunks)
    return unique_matrix[inverse_indices]


def _profile_to_text(profile_items: object) -> str:
    if profile_items is None:
        return ""
    parts: list[str] = []
    for entry in profile_items:
        if isinstance(entry, dict):
            category = str(entry.get("category", "")).strip()
            snippet = str(entry.get("text", "")).strip()
            if snippet:
                parts.append(f"[{category}] {snippet[:320]}")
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
    """Profile-conditioned bilinear probe with ZERO global bias."""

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


def _run_prb_split_audit(
    name: str,
    frame: pd.DataFrame,
    emb_profile: np.ndarray,
    emb_chosen: np.ndarray,
    emb_rejected: np.ndarray,
    emb_rubric: np.ndarray,
) -> dict[str, object]:
    profile_keys = frame["profile"].apply(
        lambda items: hashlib.sha1(_profile_to_text(items).encode("utf-8")).hexdigest()
    )
    unique_keys = [str(item) for item in profile_keys.unique().tolist()]
    train_keys, temp_keys = train_test_split(unique_keys, test_size=0.30, random_state=SEED)
    val_keys, test_keys = train_test_split(temp_keys, test_size=0.50, random_state=SEED)

    train_mask = profile_keys.isin(train_keys).to_numpy()
    val_mask = profile_keys.isin(val_keys).to_numpy()
    test_mask = profile_keys.isin(test_keys).to_numpy()

    delta = emb_chosen - emb_rejected
    len_chosen = frame["chosen"].str.len().to_numpy()
    len_rejected = frame["rejected"].str.len().to_numpy()
    len_correct_test = (len_chosen[test_mask] > len_rejected[test_mask]).astype(int)

    # Balanced sign-flipped consensus classifier fitted strictly on train.
    rng = np.random.default_rng(SEED)
    signs_tr = rng.choice([-1.0, 1.0], size=int(train_mask.sum()))
    clf = LogisticRegression(max_iter=500, fit_intercept=False, random_state=SEED)
    clf.fit(delta[train_mask] * signs_tr[:, None], (signs_tr > 0).astype(int))
    w_cons = clf.coef_[0].astype(np.float32)
    cons_correct_test = ((delta[test_mask] @ w_cons) > 0.0).astype(int)

    # Zero-shot profile cosine & oracle rubric cosine.
    zs_correct_test = (
        np.sum(emb_profile[test_mask] * emb_chosen[test_mask], axis=1)
        > np.sum(emb_profile[test_mask] * emb_rejected[test_mask], axis=1)
    ).astype(int)
    oracle_correct_test = (
        np.sum(emb_rubric[test_mask] * emb_chosen[test_mask], axis=1)
        > np.sum(emb_rubric[test_mask] * emb_rejected[test_mask], axis=1)
    ).astype(int)

    # Consensus-orthogonal residual test (removes w_cons direction from delta!).
    w_unit = w_cons / (np.linalg.norm(w_cons) + 1e-8)
    delta_orth = delta - np.outer(delta @ w_unit, w_unit)

    torch.manual_seed(SEED)
    probe = ResidualProfileProbe(dim=emb_profile.shape[1], hidden=64, dropout=0.3)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=2e-2)
    u_tr = torch.tensor(emb_profile[train_mask], dtype=torch.float32)
    d_tr = torch.tensor(delta_orth[train_mask], dtype=torch.float32)
    u_va = torch.tensor(emb_profile[val_mask], dtype=torch.float32)
    d_va = torch.tensor(delta_orth[val_mask], dtype=torch.float32)
    u_te = torch.tensor(emb_profile[test_mask], dtype=torch.float32)
    d_te = torch.tensor(delta_orth[test_mask], dtype=torch.float32)

    best_val = -1.0
    best_state = None
    for epoch in range(80):
        probe.train()
        optimizer.zero_grad()
        signs = torch.where(torch.rand(len(d_tr)) > 0.5, 1.0, -1.0)
        logits = probe(u_tr, d_tr * signs.unsqueeze(-1))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, (signs > 0).float())
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 5 == 0:
            probe.eval()
            with torch.no_grad():
                val_acc = float(torch.mean((probe(u_va, d_va) > 0.0).float()).item())
                if val_acc > best_val:
                    best_val = val_acc
                    best_state = {key: tensor.clone() for key, tensor in probe.state_dict().items()}
    if best_state is not None:
        probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        orth_preds = (probe(u_te, d_te).numpy() > 0.0).astype(int)

    lexical = {}
    for phrase in ("your interest", "based on your", "given your", "however"):
        lexical[phrase] = {
            "chosen_rate": float(frame["chosen"].str.lower().str.contains(phrase, regex=False).mean()),
            "rejected_rate": float(frame["rejected"].str.lower().str.contains(phrase, regex=False).mean()),
        }

    return {
        "name": name,
        "n_total": int(len(frame)),
        "split": {"train": int(train_mask.sum()), "val": int(val_mask.sum()), "test": int(test_mask.sum())},
        "chosen_longer_rate_full": float(np.mean(len_chosen > len_rejected)),
        "lexical_cues_full": lexical,
        "methods_test": {
            "length_only": _summarize_acc(len_correct_test),
            "global_consensus_no_profile": _summarize_acc(cons_correct_test),
            "zero_shot_profile_cosine": _summarize_acc(zs_correct_test),
            "orth_residual_profile_probe": _summarize_acc(orth_preds, {"val_acc": best_val}),
            "oracle_rubric_cosine": _summarize_acc(oracle_correct_test),
        },
        "mcnemar_orth_vs_50_coinflip": float(binomtest(int(np.sum(orth_preds)), len(orth_preds), 0.5).pvalue),
    }


def _run_part_a_prb(device: torch.device) -> dict[str, object]:
    print("\n================ PART A: FULL PRB 3-SPLIT AUDIT ================")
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
        print(f"Loading cached PRB embeddings from {PRB_CACHE}")
        cached = np.load(PRB_CACHE)
        emb_profile = cached["profile"]
        emb_chosen = cached["chosen"]
        emb_rejected = cached["rejected"]
        emb_rubric = cached["rubric"]
    else:
        emb_profile = _encode_unique_texts([_profile_to_text(item) for item in full_frame["profile"]], device)
        emb_chosen = _encode_unique_texts([str(item) for item in full_frame["chosen"]], device)
        emb_rejected = _encode_unique_texts([str(item) for item in full_frame["rejected"]], device)
        emb_rubric = _encode_unique_texts([_rubric_to_text(item) for item in full_frame["rubric_aspects"]], device, max_length=256)
        np.savez_compressed(
            PRB_CACHE,
            profile=emb_profile,
            chosen=emb_chosen,
            rejected=emb_rejected,
            rubric=emb_rubric,
        )

    split_reports: dict[str, object] = {}
    for split_name, _ in split_files:
        mask = (full_frame["__split_name__"] == split_name).to_numpy()
        report = _run_prb_split_audit(
            split_name,
            full_frame.loc[mask].reset_index(drop=True),
            emb_profile[mask],
            emb_chosen[mask],
            emb_rejected[mask],
            emb_rubric[mask],
        )
        split_reports[split_name] = report
        methods = report["methods_test"]
        print(
            f"  [{split_name:34s}] len={methods['length_only']['accuracy']:.3f} "
            f"cons={methods['global_consensus_no_profile']['accuracy']:.3f} "
            f"zs={methods['zero_shot_profile_cosine']['accuracy']:.3f} "
            f"orth_probe={methods['orth_residual_profile_probe']['accuracy']:.3f} (p={report['mcnemar_orth_vs_50_coinflip']:.3g}) "
            f"oracle={methods['oracle_rubric_cosine']['accuracy']:.3f}"
        )

    pooled = _run_prb_split_audit("POOLED_ALL3", full_frame.reset_index(drop=True), emb_profile, emb_chosen, emb_rejected, emb_rubric)
    methods_p = pooled["methods_test"]
    print(
        f"  [{'POOLED_ALL3':34s}] len={methods_p['length_only']['accuracy']:.3f} "
        f"cons={methods_p['global_consensus_no_profile']['accuracy']:.3f} "
        f"zs={methods_p['zero_shot_profile_cosine']['accuracy']:.3f} "
        f"orth_probe={methods_p['orth_residual_profile_probe']['accuracy']:.3f} (p={pooled['mcnemar_orth_vs_50_coinflip']:.3g}) "
        f"oracle={methods_p['oracle_rubric_cosine']['accuracy']:.3f}"
    )
    split_reports["POOLED_ALL3"] = pooled
    return split_reports


def _build_prism_pairs(max_pairs_per_user: int = 12) -> list[dict[str, object]]:
    """Build strict within-turn (chosen vs lower-scored alternative) pairs per user."""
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
        chosen_item = chosen_list[0]
        chosen_score = chosen_item.get("score")
        chosen_text = str(chosen_item.get("model_response", "")).strip()
        if chosen_score is None or not chosen_text:
            continue
        # Sort rejected options by score ascending so strongest disagreement comes first if multiple exist.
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
    filtered_pairs: list[dict[str, object]] = []
    for user_id in sorted(pairs_by_user.keys()):
        user_pairs = pairs_by_user[user_id]
        if len(user_pairs) < 4:
            continue
        # Keep deterministic order by conversation & turn (chronological proxy) and cap per user.
        user_pairs.sort(key=lambda item: (str(item["conv_id"]), int(item["turn"]), -float(item["score_gap"])))
        if len(user_pairs) > max_pairs_per_user:
            keep_indices = sorted(rng.choice(len(user_pairs), size=max_pairs_per_user, replace=False).tolist())
            user_pairs = [user_pairs[index] for index in keep_indices]
        filtered_pairs.extend(user_pairs)
    return filtered_pairs


class SetUserTasteEncoder(nn.Module):
    """Deep-set encoder mapping a user's support deltas D_u -> taste vector z_u.

    Uses odd/tanh-like anti-symmetric pooling so sign-flipping D_u -> -D_u can
    cleanly negate z_u (matching SPL's ideal-point swap geometry).
    """

    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.pair_encoder = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden, bias=False),
        )
        self.query_proj = nn.Linear(dim, hidden, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def encode_support(self, support_deltas: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.pair_encoder(support_deltas)
        if weights is None:
            return torch.mean(encoded, dim=0)
        denom = torch.sum(weights) + 1e-6
        return torch.sum(encoded * weights.unsqueeze(-1), dim=0) / denom

    def score_query(self, user_latent: torch.Tensor, query_deltas: torch.Tensor) -> torch.Tensor:
        query_latent = self.query_proj(query_deltas)
        return self.scale * torch.sum(query_latent * user_latent.unsqueeze(0), dim=-1) / np.sqrt(user_latent.shape[0])


def _train_prism_set_model(
    user_batches_tr: list[dict[str, torch.Tensor]],
    user_batches_va: list[dict[str, torch.Tensor]],
    user_batches_te: list[dict[str, torch.Tensor]],
    dim: int,
    device: torch.device,
    *,
    mode: str,
    swap_weight: float = 0.5,
    epochs: int = 35,
    lr: float = 2e-3,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Train residual set encoder on top of frozen global consensus logits."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = SetUserTasteEncoder(dim=dim, hidden=64, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    best_val = -1.0
    best_state = None
    rng = np.random.default_rng(SEED)

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(user_batches_tr))
        for start in range(0, len(order), 64):
            batch_indices = order[start : start + 64]
            optimizer.zero_grad()
            losses = []
            for user_index in batch_indices:
                bundle = user_batches_tr[int(user_index)]
                sup_delta = bundle["sup_delta"]
                qry_delta = bundle["qry_delta"]
                qry_cons = bundle["qry_cons"]
                sup_weight = bundle["sup_cm_weight"] if mode == "spl_craft_matched" else None

                z_pos = model.encode_support(sup_delta, sup_weight)
                # Random sign flip on query prevents trivial intercept cheating.
                resid_pos = model.score_query(z_pos, qry_delta)
                logits_pos = qry_cons + resid_pos
                bt_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits_pos, torch.ones_like(logits_pos)
                )

                if mode in ("spl_raw_swap", "spl_craft_matched"):
                    z_neg = model.encode_support(-sup_delta, sup_weight)
                    resid_neg = model.score_query(z_neg, -qry_delta)
                    logits_neg = (-qry_cons) + resid_neg
                    bt_swap = nn.functional.binary_cross_entropy_with_logits(
                        logits_neg, torch.zeros_like(logits_neg)
                    )
                    # SPL mirror constraint: flipping support negates latent.
                    mirror_loss = torch.mean((z_pos + z_neg) ** 2)
                    weight_scale = torch.mean(sup_weight) if sup_weight is not None else 1.0
                    total_user_loss = 0.5 * (bt_loss + bt_swap) + swap_weight * weight_scale * mirror_loss
                else:
                    total_user_loss = bt_loss
                losses.append(total_user_loss)
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            val_hits = 0
            val_total = 0
            with torch.no_grad():
                for bundle in user_batches_va:
                    sup_weight = bundle["sup_cm_weight"] if mode == "spl_craft_matched" else None
                    z_user = model.encode_support(bundle["sup_delta"], sup_weight)
                    scores = bundle["qry_cons"] + model.score_query(z_user, bundle["qry_delta"])
                    val_hits += int(torch.sum(scores > 0.0).item())
                    val_total += int(len(scores))
            val_acc = val_hits / max(1, val_total)
            if val_acc > best_val:
                best_val = val_acc
                best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_preds: list[np.ndarray] = []
    latents: list[np.ndarray] = []
    flip_hits = 0
    flip_total = 0
    with torch.no_grad():
        for bundle in user_batches_te:
            sup_weight = bundle["sup_cm_weight"] if mode == "spl_craft_matched" else None
            z_pos = model.encode_support(bundle["sup_delta"], sup_weight)
            z_neg = model.encode_support(-bundle["sup_delta"], sup_weight)
            resid_pos = model.score_query(z_pos, bundle["qry_delta"])
            resid_neg = model.score_query(z_neg, bundle["qry_delta"])
            scores = bundle["qry_cons"] + resid_pos
            test_preds.append((scores > 0.0).cpu().numpy().astype(int))
            latents.append(z_pos.cpu().numpy())
            # Counter-support flip check on the residual taste term itself.
            flip_hits += int(torch.sum((resid_pos * resid_neg) < 0.0).item())
            flip_total += int(len(resid_pos))

    latent_mat = np.vstack(latents)
    norms = np.linalg.norm(latent_mat, axis=1, keepdims=True) + 1e-8
    unit_latents = latent_mat / norms
    sim = unit_latents @ unit_latents.T
    off_diag = sim[~np.eye(len(unit_latents), dtype=bool)]
    diagnostics = {
        "user_latent_mean_std": float(np.mean(np.std(latent_mat, axis=0))),
        "user_latent_mean_offdiag_cos": float(np.mean(off_diag)),
        "counter_support_resid_flip_rate": float(flip_hits / max(1, flip_total)),
        "learned_scale": float(model.scale.item()),
    }
    return np.concatenate(test_preds), float(best_val), diagnostics


def _run_part_b_prism(device: torch.device) -> dict[str, object]:
    print("\n================ PART B: PRISM MULTI-PAIR SPL AUDIT ================")
    pairs = _build_prism_pairs(max_pairs_per_user=12)
    pair_df = pd.DataFrame(pairs)
    unique_users = sorted(pair_df["user_id"].unique().tolist())
    print(f"Built {len(pair_df)} strict PRISM pairs across {len(unique_users)} users (>=4 pairs/user)")

    if PRISM_CACHE.exists():
        print(f"Loading cached PRISM embeddings from {PRISM_CACHE}")
        cached = np.load(PRISM_CACHE)
        emb_chosen = cached["chosen"]
        emb_rejected = cached["rejected"]
    else:
        emb_chosen = _encode_unique_texts(pair_df["chosen"].tolist(), device, batch_size=128, max_length=384)
        emb_rejected = _encode_unique_texts(pair_df["rejected"].tolist(), device, batch_size=128, max_length=384)
        np.savez_compressed(PRISM_CACHE, chosen=emb_chosen, rejected=emb_rejected)

    delta_all = (emb_chosen - emb_rejected).astype(np.float32)
    len_chosen = pair_df["chosen"].str.len().to_numpy()
    len_rejected = pair_df["rejected"].str.len().to_numpy()
    pair_df["len_correct"] = (len_chosen > len_rejected).astype(int)

    # Strict unseen-user split: 70% train / 15% val / 15% test users.
    train_users, temp_users = train_test_split(unique_users, test_size=0.30, random_state=SEED)
    val_users, test_users = train_test_split(temp_users, test_size=0.50, random_state=SEED)
    train_user_set = set(train_users)
    val_user_set = set(val_users)
    test_user_set = set(test_users)

    # Fit global consensus logistic classifier strictly on train users' pairs.
    train_pair_indices = np.where(pair_df["user_id"].isin(train_user_set).to_numpy())[0]
    rng = np.random.default_rng(SEED)
    signs_tr = rng.choice([-1.0, 1.0], size=len(train_pair_indices))
    cons_clf = LogisticRegression(max_iter=500, fit_intercept=False, random_state=SEED)
    cons_clf.fit(delta_all[train_pair_indices] * signs_tr[:, None], (signs_tr > 0).astype(int))
    w_cons = cons_clf.coef_[0].astype(np.float32)
    all_cons_logits = delta_all @ w_cons
    # Probability margin |2p - 1| acts as craft-gap proxy for craft_matched_swap_weight.
    all_cons_probs = 1.0 / (1.0 + np.exp(-np.clip(all_cons_logits, -30.0, 30.0)))
    all_cm_weights = craft_matched_swap_weight(all_cons_probs, 1.0 - all_cons_probs, alpha_cm=3.0).astype(np.float32)

    def _build_user_bundles(user_list: list[str]) -> list[dict[str, torch.Tensor]]:
        bundles = []
        for user_id in user_list:
            indices = np.where((pair_df["user_id"] == user_id).to_numpy())[0]
            split_k = max(2, len(indices) // 2)
            sup_idx = indices[:split_k]
            qry_idx = indices[split_k:]
            if len(qry_idx) == 0:
                continue
            bundles.append(
                {
                    "user_id": user_id,
                    "sup_delta": torch.tensor(delta_all[sup_idx], dtype=torch.float32, device=device),
                    "qry_delta": torch.tensor(delta_all[qry_idx], dtype=torch.float32, device=device),
                    "qry_cons": torch.tensor(all_cons_logits[qry_idx], dtype=torch.float32, device=device),
                    "sup_cm_weight": torch.tensor(all_cm_weights[sup_idx], dtype=torch.float32, device=device),
                    "qry_len_correct": pair_df["len_correct"].to_numpy()[qry_idx],
                    "qry_abs_cons": np.abs(all_cons_logits[qry_idx]),
                }
            )
        return bundles

    bundles_tr = _build_user_bundles(train_users)
    bundles_va = _build_user_bundles(val_users)
    bundles_te = _build_user_bundles(test_users)

    # Validation median |s_cons| defines High-Craft-Gap vs Craft-Matched / Contested strata.
    val_abs_cons = np.concatenate([bundle["qry_abs_cons"] for bundle in bundles_va])
    gap_median = float(np.median(val_abs_cons))

    test_len_correct = np.concatenate([bundle["qry_len_correct"] for bundle in bundles_te])
    test_cons_logits = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_te])
    test_abs_cons = np.abs(test_cons_logits)
    high_gap_mask = test_abs_cons >= gap_median
    contested_mask = ~high_gap_mask

    # Zero-shot support prototype: z_u = mean(D_u).
    proto_scores_va = np.concatenate(
        [
            (bundle["qry_delta"] @ bundle["sup_delta"].mean(dim=0)).cpu().numpy()
            for bundle in bundles_va
        ]
    )
    cons_logits_va = np.concatenate([bundle["qry_cons"].cpu().numpy() for bundle in bundles_va])
    proto_scores_te = np.concatenate(
        [
            (bundle["qry_delta"] @ bundle["sup_delta"].mean(dim=0)).cpu().numpy()
            for bundle in bundles_te
        ]
    )
    best_alpha = 0.0
    best_blend_va = -1.0
    for alpha in np.linspace(0.0, 20.0, 41):
        acc = float(np.mean((cons_logits_va + alpha * proto_scores_va) > 0.0))
        if acc > best_blend_va:
            best_blend_va = acc
            best_alpha = float(alpha)

    preds_cons = (test_cons_logits > 0.0).astype(int)
    preds_proto = (proto_scores_te > 0.0).astype(int)
    preds_blend = ((test_cons_logits + best_alpha * proto_scores_te) > 0.0).astype(int)

    # Train 3 neural set encoders on RTX 3060.
    dim = delta_all.shape[1]
    preds_no_swap, val_no_swap, diag_no_swap = _train_prism_set_model(
        bundles_tr, bundles_va, bundles_te, dim, device, mode="no_swap"
    )
    preds_spl_raw, val_spl_raw, diag_spl_raw = _train_prism_set_model(
        bundles_tr, bundles_va, bundles_te, dim, device, mode="spl_raw_swap"
    )
    preds_spl_cm, val_spl_cm, diag_spl_cm = _train_prism_set_model(
        bundles_tr, bundles_va, bundles_te, dim, device, mode="spl_craft_matched"
    )

    def _pack(preds: np.ndarray, extra: dict[str, object] | None = None) -> dict[str, object]:
        payload = _summarize_acc(preds, extra)
        payload["high_craft_gap"] = _summarize_acc(preds[high_gap_mask])
        payload["craft_matched_contested"] = _summarize_acc(preds[contested_mask])
        return payload

    methods = {
        "length_only": _pack(test_len_correct),
        "global_consensus_no_user": _pack(preds_cons),
        "zero_shot_support_prototype": _pack(preds_proto),
        "consensus_plus_prototype": _pack(preds_blend, {"val_tuned_alpha": best_alpha, "val_acc": best_blend_va}),
        "trained_set_encoder_no_swap": _pack(preds_no_swap, {"val_acc": val_no_swap, "diagnostics": diag_no_swap}),
        "trained_spl_raw_swap": _pack(preds_spl_raw, {"val_acc": val_spl_raw, "diagnostics": diag_spl_raw}),
        "trained_spl_craft_matched": _pack(preds_spl_cm, {"val_acc": val_spl_cm, "diagnostics": diag_spl_cm}),
    }

    print(
        f"Test queries={len(test_len_correct)} "
        f"(high_gap={int(high_gap_mask.sum())}, contested={int(contested_mask.sum())}, val_gap_median={gap_median:.3f})"
    )
    for name, stats in methods.items():
        print(
            f"  {name:30s}: all={stats['accuracy']:.4f} "
            f"high_gap={stats['high_craft_gap']['accuracy']:.4f} "
            f"contested={stats['craft_matched_contested']['accuracy']:.4f}"
        )

    mcnemar = {
        "spl_raw_vs_consensus": _exact_mcnemar(preds_spl_raw, preds_cons),
        "spl_cm_vs_consensus": _exact_mcnemar(preds_spl_cm, preds_cons),
        "spl_cm_vs_spl_raw": _exact_mcnemar(preds_spl_cm, preds_spl_raw),
        "spl_cm_vs_no_swap": _exact_mcnemar(preds_spl_cm, preds_no_swap),
        "blend_vs_consensus": _exact_mcnemar(preds_blend, preds_cons),
        "proto_vs_length": _exact_mcnemar(preds_proto, test_len_correct),
    }
    print("McNemar (all test queries):", json.dumps(mcnemar, indent=2))
    print("SPL_raw diag:", json.dumps(diag_spl_raw))
    print("SPL_cm diag :", json.dumps(diag_spl_cm))

    return {
        "dataset": "HannahRoseKirk/prism-alignment",
        "license": "prompts CC-BY-4.0 / responses CC-BY-NC-4.0 (research-only)",
        "n_pairs_used": int(len(pair_df)),
        "n_users_used": int(len(unique_users)),
        "split_users": {"train": len(train_users), "val": len(val_users), "test": len(test_users)},
        "n_test_queries": int(len(test_len_correct)),
        "n_high_craft_gap": int(high_gap_mask.sum()),
        "n_craft_matched_contested": int(contested_mask.sum()),
        "val_abs_cons_median": gap_median,
        "methods_test": methods,
        "mcnemar_all": mcnemar,
    }


def main() -> None:
    device = _get_device()
    part_a = _run_part_a_prb(device)
    part_b = _run_part_b_prism(device)
    output = {
        "embedding_model": MODEL_NAME,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "part_a_prb_all3": part_a,
        "part_b_prism_multipair_spl": part_b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
