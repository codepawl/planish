"""Pilot 0B: Text branch craft-matched taste probe on Personalized-RewardBench.

Compares five probes on a strict profile-grouped held-out test split:
1. Length-only audit baseline (checks verbosity confound).
2. Global consensus-only probe on e(chosen) - e(rejected) ignoring profile.
3. Zero-shot profile cosine alignment: cos(e(profile), e(chosen)) vs rejected.
4. Bilinear user-conditioned Bradley-Terry probe (no swap-mirroring).
5. SPL swap-mirrored user-conditioned probe (adds negated difference mirrors).

Runs embedding extraction on CUDA when available (cached to planish/data/prb/).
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
DATA_PATH = REPO_ROOT / "planish" / "data" / "prb" / "art_entertainment.parquet"
CACHE_PATH = REPO_ROOT / "planish" / "data" / "prb" / "bge_small_embeddings.npz"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot0b_text_probe.json"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
SEED = 42


def _wilson_ci(correct: int, total: int, z_score: float = 1.959964) -> tuple[float, float]:
    """Return 95% Wilson score interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    proportion = correct / total
    denom = 1.0 + (z_score**2) / total
    center = (proportion + (z_score**2) / (2.0 * total)) / denom
    half_width = (
        z_score
        * np.sqrt((proportion * (1.0 - proportion) + (z_score**2) / (4.0 * total)) / total)
        / denom
    )
    return (float(max(0.0, center - half_width)), float(min(1.0, center + half_width)))


def _exact_mcnemar_p(preds_a: np.ndarray, preds_b: np.ndarray) -> dict[str, float | int]:
    """Exact binomial McNemar test comparing two binary correctness vectors."""
    a_only = int(np.sum((preds_a == 1) & (preds_b == 0)))
    b_only = int(np.sum((preds_a == 0) & (preds_b == 1)))
    discordant = a_only + b_only
    if discordant == 0:
        return {"a_only": a_only, "b_only": b_only, "p_value": 1.0}
    p_value = float(binomtest(a_only, discordant, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def _profile_to_text(profile_items: object) -> str:
    """Flatten a user's historical profile entries into a single text snippet."""
    if profile_items is None:
        return ""
    parts: list[str] = []
    for entry in profile_items:
        if isinstance(entry, dict):
            cat = str(entry.get("category", "")).strip()
            txt = str(entry.get("text", "")).strip()
            if txt:
                parts.append(f"[{cat}] {txt[:320]}")
    return "\n".join(parts[:6])


def _rubric_to_text(rubric_items: object) -> str:
    """Flatten rubric_aspects strictly for optional upper-bound oracle diagnostic."""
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


@torch.no_grad()
def _encode_texts(texts: list[str], batch_size: int = 64, max_length: int = 512) -> np.ndarray:
    """Encode texts into L2-normalized dense vectors on GPU when available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding {len(texts)} texts with {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        outputs = model(**encoded)
        # BGE uses [CLS] pooling followed by L2 normalization.
        pooled = outputs.last_hidden_state[:, 0]
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        chunks.append(normalized.cpu().numpy().astype(np.float32))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(chunks)


def _load_or_build_embeddings(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    if CACHE_PATH.exists():
        print(f"Loading cached embeddings from {CACHE_PATH}")
        data = np.load(CACHE_PATH)
        return {key: data[key] for key in data.files}

    profile_texts = [_profile_to_text(item) for item in frame["profile"]]
    chosen_texts = [str(item) for item in frame["chosen"]]
    rejected_texts = [str(item) for item in frame["rejected"]]
    question_texts = [str(item) for item in frame["question"]]
    rubric_texts = [_rubric_to_text(item) for item in frame["rubric_aspects"]]

    emb_profile = _encode_texts(profile_texts)
    emb_chosen = _encode_texts(chosen_texts)
    emb_rejected = _encode_texts(rejected_texts)
    emb_question = _encode_texts(question_texts, max_length=256)
    emb_rubric = _encode_texts(rubric_texts, max_length=256)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        profile=emb_profile,
        chosen=emb_chosen,
        rejected=emb_rejected,
        question=emb_question,
        rubric=emb_rubric,
    )
    print(f"Cached embeddings to {CACHE_PATH}")
    return {
        "profile": emb_profile,
        "chosen": emb_chosen,
        "rejected": emb_rejected,
        "question": emb_question,
        "rubric": emb_rubric,
    }


class UserConditionedProbe(nn.Module):
    """Low-rank bilinear + residual linear taste probe conditioned on user profile."""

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
        self.global_bias = nn.Linear(dim, 1, bias=False)

    def score_delta(self, user_vec: torch.Tensor, delta_vec: torch.Tensor) -> torch.Tensor:
        user_latent = self.user_proj(user_vec)
        delta_latent = self.delta_proj(delta_vec)
        interaction = torch.sum(user_latent * delta_latent, dim=-1) / np.sqrt(user_latent.shape[-1])
        return interaction + self.global_bias(delta_vec).squeeze(-1)


def _train_bt_probe(
    profile_tr: np.ndarray,
    delta_tr: np.ndarray,
    profile_va: np.ndarray,
    delta_va: np.ndarray,
    profile_te: np.ndarray,
    delta_te: np.ndarray,
    *,
    use_swap_mirror: bool = False,
    swap_weight: float = 0.5,
    epochs: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Train Bradley-Terry user-conditioned probe with optional SPL swap-mirroring.

    Note on swap-mirroring: flipping delta -> -delta swaps chosen/rejected labels,
    so the implied user taste vector must negate (mu(D_swap) = -mu(D)). We enforce
    anti-symmetry on the user projection across sign-flipped delta context, and also
    compute variance of user latents to measure posterior collapse.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dim = profile_tr.shape[1]
    model = UserConditionedProbe(dim=dim, hidden=64, dropout=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    u_tr = torch.tensor(profile_tr, dtype=torch.float32)
    d_tr = torch.tensor(delta_tr, dtype=torch.float32)
    u_va = torch.tensor(profile_va, dtype=torch.float32)
    d_va = torch.tensor(delta_va, dtype=torch.float32)
    u_te = torch.tensor(profile_te, dtype=torch.float32)
    d_te = torch.tensor(delta_te, dtype=torch.float32)

    best_val_acc = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        # Symmetrize training signs (50% positive, 50% swapped label=0) to avoid trivial +bias.
        signs = torch.where(torch.rand(len(d_tr)) > 0.5, 1.0, -1.0)
        d_signed = d_tr * signs.unsqueeze(-1)
        logits = model.score_delta(u_tr, d_signed)
        targets = (signs > 0).float()
        bt_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)

        total_loss = bt_loss
        if use_swap_mirror:
            # SPL-inspired anti-symmetry regularization:
            # swapping chosen/rejected must negate the interaction score cleanly,
            # preventing global bias absorption or user-latent collapse.
            logits_swap = model.score_delta(u_tr, -d_signed)
            swap_loss = torch.mean((logits + logits_swap) ** 2)
            # Variance floor keeps user latents spread across diverse profiles.
            z_user = model.user_proj(u_tr)
            z_std = torch.sqrt(torch.var(z_user, dim=0) + 1e-6)
            var_loss = torch.mean(torch.relu(0.35 - z_std))
            # Push global_bias toward 0 so the model cannot cheat with consensus bias.
            bias_penalty = torch.mean(model.global_bias.weight**2)
            total_loss = bt_loss + swap_weight * (swap_loss + 0.5 * var_loss + 0.5 * bias_penalty)

        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_scores = model.score_delta(u_va, d_va).numpy()
                val_acc = float(np.mean(val_scores > 0.0))
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_scores = model.score_delta(u_te, d_te).numpy()
        z_test = model.user_proj(u_te).numpy()
        # Effective rank proxy via mean per-dim std and cosine diversity across users.
        z_norm = z_test / (np.linalg.norm(z_test, axis=1, keepdims=True) + 1e-8)
        sim_mat = z_norm @ z_norm.T
        off_diag = sim_mat[~np.eye(len(z_norm), dtype=bool)]
        diagnostics = {
            "user_latent_mean_std": float(np.mean(np.std(z_test, axis=0))),
            "user_latent_mean_offdiag_cos": float(np.mean(off_diag)),
            "global_bias_l2": float(torch.norm(model.global_bias.weight).item()),
        }
    return (test_scores > 0.0).astype(int), best_val_acc, diagnostics


def main() -> None:
    frame = pd.read_parquet(DATA_PATH)
    # Leakage-free grouping by SHA-1 hash of concatenated profile texts.
    profile_keys = frame["profile"].apply(
        lambda items: hashlib.sha1(_profile_to_text(items).encode("utf-8")).hexdigest()
    )
    unique_keys = [str(item) for item in profile_keys.unique().tolist()]
    train_keys, temp_keys = train_test_split(unique_keys, test_size=0.30, random_state=SEED)
    val_keys, test_keys = train_test_split(temp_keys, test_size=0.50, random_state=SEED)

    train_mask = profile_keys.isin(train_keys).to_numpy()
    val_mask = profile_keys.isin(val_keys).to_numpy()
    test_mask = profile_keys.isin(test_keys).to_numpy()
    print(f"Split sizes (grouped by profile hash): train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}")

    embs = _load_or_build_embeddings(frame)
    emb_profile = embs["profile"]
    emb_chosen = embs["chosen"]
    emb_rejected = embs["rejected"]
    emb_rubric = embs["rubric"]
    delta = emb_chosen - emb_rejected

    # Lexical artifact audit (explains non-personalized style shortcuts).
    lexical_cues = {}
    for phrase in ("given your", "based on your", "your interest", "however"):
        lexical_cues[phrase] = {
            "chosen_rate": float(frame["chosen"].str.lower().str.contains(phrase, regex=False).mean()),
            "rejected_rate": float(frame["rejected"].str.lower().str.contains(phrase, regex=False).mean()),
        }

    # 1. Length-only audit baseline (test set + full set).
    len_chosen = frame["chosen"].str.len().to_numpy()
    len_rejected = frame["rejected"].str.len().to_numpy()
    len_correct_all = (len_chosen > len_rejected).astype(int)
    len_correct_test = len_correct_all[test_mask]

    # 2. Global consensus-only probe (ignores user profile completely).
    # Create balanced sign-flipped training pairs so logistic regression learns direction w^T(delta).
    rng = np.random.default_rng(SEED)
    signs_tr = rng.choice([-1.0, 1.0], size=int(train_mask.sum()))
    x_cons_tr = delta[train_mask] * signs_tr[:, None]
    y_cons_tr = (signs_tr > 0).astype(int)
    cons_clf = LogisticRegression(C=1.0, max_iter=500, fit_intercept=False, random_state=SEED)
    cons_clf.fit(x_cons_tr, y_cons_tr)
    cons_scores_test = delta[test_mask] @ cons_clf.coef_[0]
    cons_correct_test = (cons_scores_test > 0.0).astype(int)

    # 3. Zero-shot profile cosine alignment.
    cos_chosen = np.sum(emb_profile * emb_chosen, axis=1)
    cos_rejected = np.sum(emb_profile * emb_rejected, axis=1)
    zs_correct_all = (cos_chosen > cos_rejected).astype(int)
    zs_correct_test = zs_correct_all[test_mask]

    # 3b. Oracle diagnostic: zero-shot cosine against explicit rubric_aspects text (upper bound only).
    rub_chosen = np.sum(emb_rubric * emb_chosen, axis=1)
    rub_rejected = np.sum(emb_rubric * emb_rejected, axis=1)
    oracle_correct_test = (rub_chosen[test_mask] > rub_rejected[test_mask]).astype(int)

    # 4. Trained bilinear/MLP user-conditioned probe (standard BT, no swap).
    bt_correct_test, bt_val_acc, bt_diag = _train_bt_probe(
        emb_profile[train_mask],
        delta[train_mask],
        emb_profile[val_mask],
        delta[val_mask],
        emb_profile[test_mask],
        delta[test_mask],
        use_swap_mirror=False,
        seed=SEED,
    )

    # 5. SPL swap-mirrored user-conditioned probe.
    spl_correct_test, spl_val_acc, spl_diag = _train_bt_probe(
        emb_profile[train_mask],
        delta[train_mask],
        emb_profile[val_mask],
        delta[val_mask],
        emb_profile[test_mask],
        delta[test_mask],
        use_swap_mirror=True,
        swap_weight=0.5,
        seed=SEED,
    )

    def _summarize(correct_vec: np.ndarray, extra: dict | None = None) -> dict[str, object]:
        hits = int(np.sum(correct_vec))
        total = int(len(correct_vec))
        low, high = _wilson_ci(hits, total)
        entry: dict[str, object] = {
            "accuracy": float(hits / total),
            "hits": hits,
            "total": total,
            "wilson_95_ci": [low, high],
        }
        if extra:
            entry.update(extra)
        return entry

    results = {
        "dataset": "QiyaoMa/Personalized-RewardBench::Art_and_Entertainment",
        "license": "Apache-2.0",
        "embedding_model": MODEL_NAME,
        "split": {
            "grouped_by": "sha1(profile_text)",
            "seed": SEED,
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "length_audit_full": {
            "mean_len_chosen": float(np.mean(len_chosen)),
            "mean_len_rejected": float(np.mean(len_rejected)),
            "chosen_longer_rate_full": float(np.mean(len_correct_all)),
        },
        "lexical_shortcut_audit_full": lexical_cues,
        "methods_test": {
            "length_only": _summarize(len_correct_test),
            "global_consensus_no_profile": _summarize(cons_correct_test),
            "zero_shot_profile_cosine": _summarize(zs_correct_test),
            "trained_bt_no_swap": _summarize(
                bt_correct_test,
                {"val_accuracy": bt_val_acc, "diagnostics": bt_diag},
            ),
            "trained_spl_swap_mirror": _summarize(
                spl_correct_test,
                {"val_accuracy": spl_val_acc, "diagnostics": spl_diag},
            ),
            "oracle_rubric_cosine_upper_bound": _summarize(oracle_correct_test),
        },
        "mcnemar_test": {
            "spl_vs_bt": _exact_mcnemar_p(spl_correct_test, bt_correct_test),
            "spl_vs_consensus": _exact_mcnemar_p(spl_correct_test, cons_correct_test),
            "spl_vs_length": _exact_mcnemar_p(spl_correct_test, len_correct_test),
            "bt_vs_consensus": _exact_mcnemar_p(bt_correct_test, cons_correct_test),
            "zeroshot_vs_length": _exact_mcnemar_p(zs_correct_test, len_correct_test),
        },
    }

    print("\n=== Pilot 0B Results (Held-out Test Split) ===")
    for name, stats in results["methods_test"].items():
        ci = stats["wilson_95_ci"]
        print(f"  {name:34s}: {stats['accuracy']:.4f} ({stats['hits']}/{stats['total']}) 95% CI [{ci[0]:.4f}, {ci[1]:.4f}]")
    print("\nLength bias (full 767 pairs):", json.dumps(results["length_audit_full"]))
    print("McNemar tests:", json.dumps(results["mcnemar_test"], indent=2))
    print("BT diagnostics:", json.dumps(bt_diag))
    print("SPL diagnostics:", json.dumps(spl_diag))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
