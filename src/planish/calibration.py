"""Active UI taste calibration, SQLite state, brief export, and render scoring."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from planish.anti_slop import audit_ui_slop
from planish.creative_grammar import (
    build_multi_ref_blend,
    build_typed_taste_rubrics,
    sample_design_attributes,
)
from planish.scoring import maya_utility_multiplicative, monotonic_lexicographic_score
from planish.ui_features import compute_loupe_vdet, extract_html_structural_stats, fuse_dual_density
from planish.visual_diff import build_visual_diff_packet

AXES = ("density", "warmth", "expressiveness", "contrast_mood", "typographic_voice", "novelty")
RECOMMENDED_STEPS = 6


def get_repo_root() -> Path:
    """Locate repository root containing `fixtures/calibration/catalog.json`."""
    override = os.environ.get("PLANISH_HOME", "").strip()
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def get_state_db_path() -> Path:
    """Resolve SQLite state database location (`PLANISH_STATE_DIR` override)."""
    override = os.environ.get("PLANISH_STATE_DIR", "").strip()
    if override:
        state_dir = Path(override).resolve()
    else:
        state_dir = Path.home() / ".planish"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / "state.db"


def load_catalog(catalog_path: Path | None = None) -> list[dict[str, object]]:
    """Load the craft-verified UI calibration template catalog."""
    resolved = catalog_path or (get_repo_root() / "fixtures" / "calibration" / "catalog.json")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    templates = data.get("templates", [])
    if not isinstance(templates, list) or len(templates) < 2:
        raise ValueError(f"Catalog must define at least 2 templates: {resolved}")
    return templates


def _style_vector(template: dict[str, object]) -> np.ndarray:
    coords = template["style_vector"]
    return np.array([float(coords[axis]) for axis in AXES], dtype=np.float64)


def load_exemplar_embeddings(path: Path | None = None) -> dict[str, dict[str, object]]:
    """Load bundled 32-dim exemplar embeddings generated from the calibration catalog."""
    resolved = path or (get_repo_root() / "fixtures" / "calibration" / "exemplar_embeddings.json")
    if not resolved.is_file():
        return {}
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    entries = payload.get("exemplars", {})
    return dict(entries) if isinstance(entries, dict) else {}


def load_m_canon(path: Path | None = None) -> list[dict[str, object]]:
    """Load real frontier reference metadata and 32-dim embeddings (`m_canon.json`)."""
    resolved = path or (get_repo_root() / "fixtures" / "calibration" / "m_canon.json")
    if not resolved.is_file():
        return []
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    sites = payload.get("sites", [])
    return list(sites) if isinstance(sites, list) else []


def _normalize_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return None
    return (vector / norm).astype(np.float64)


class TasteStore:
    """SQLite-backed per-workspace, per-context taste state for `planish`."""

    def __init__(
        self,
        db_path: Path | None = None,
        catalog_path: Path | None = None,
        exemplar_embeddings_path: Path | None = None,
        m_canon_path: Path | None = None,
    ) -> None:
        self.db_path = db_path or get_state_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.catalog = load_catalog(catalog_path)
        self.catalog_by_id = {str(item["id"]): item for item in self.catalog}
        self.exemplar_embeddings = load_exemplar_embeddings(exemplar_embeddings_path)
        self.m_canon = load_m_canon(m_canon_path)
        self._init_schema()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS taste_profiles (
                    workspace_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    latent_json TEXT NOT NULL,
                    uncertainty_json TEXT NOT NULL,
                    seen_pairs_json TEXT NOT NULL,
                    step INTEGER NOT NULL DEFAULT 0,
                    taste_32d_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (workspace_id, context)
                )
                """
            )
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(taste_profiles)").fetchall()
            }
            if "taste_32d_json" not in columns:
                connection.execute(
                    "ALTER TABLE taste_profiles ADD COLUMN taste_32d_json TEXT NOT NULL DEFAULT '[]'"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS taste_choices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    pair_id TEXT NOT NULL,
                    option_a TEXT NOT NULL,
                    option_b TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_pairs (
                    pair_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    option_a TEXT NOT NULL,
                    option_b TEXT NOT NULL,
                    axis_probe TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS render_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    target TEXT NOT NULL,
                    emb_32d_json TEXT NOT NULL DEFAULT '[]',
                    struct_stats_json TEXT NOT NULL DEFAULT '[]',
                    config_signature TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )

    def _load_profile(
        self,
        workspace_id: str,
        context: str,
    ) -> tuple[np.ndarray, np.ndarray, list[str], int]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT latent_json, uncertainty_json, seen_pairs_json, step "
                "FROM taste_profiles WHERE workspace_id = ? AND context = ?",
                (workspace_id, context),
            ).fetchone()
        if row is None:
            latent = np.zeros(len(AXES), dtype=np.float64)
            uncertainty = np.ones(len(AXES), dtype=np.float64)
            return latent, uncertainty, [], 0
        return (
            np.array(json.loads(row["latent_json"]), dtype=np.float64),
            np.array(json.loads(row["uncertainty_json"]), dtype=np.float64),
            list(json.loads(row["seen_pairs_json"])),
            int(row["step"]),
        )

    def _save_profile(
        self,
        workspace_id: str,
        context: str,
        latent: np.ndarray,
        uncertainty: np.ndarray,
        seen_pairs: list[str],
        step: int,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO taste_profiles (
                    workspace_id, context, latent_json, uncertainty_json, seen_pairs_json, step, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_id, context) DO UPDATE SET
                    latent_json = excluded.latent_json,
                    uncertainty_json = excluded.uncertainty_json,
                    seen_pairs_json = excluded.seen_pairs_json,
                    step = excluded.step,
                    updated_at = excluded.updated_at
                """,
                (
                    workspace_id,
                    context,
                    json.dumps([round(float(value), 6) for value in latent]),
                    json.dumps([round(float(value), 6) for value in uncertainty]),
                    json.dumps(seen_pairs),
                    int(step),
                    time.time(),
                ),
            )

    def _load_taste_32d(self, workspace_id: str, context: str) -> np.ndarray | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT taste_32d_json FROM taste_profiles WHERE workspace_id = ? AND context = ?",
                (workspace_id, context),
            ).fetchone()
        if row is None:
            return None
        parsed = json.loads(row["taste_32d_json"] or "[]")
        if not isinstance(parsed, list) or len(parsed) != 32:
            return None
        return _normalize_vector(np.array(parsed, dtype=np.float64))

    def _save_taste_32d(self, workspace_id: str, context: str, vector: np.ndarray) -> None:
        unit_vec = _normalize_vector(vector)
        if unit_vec is None:
            return
        encoded = json.dumps([round(float(value), 6) for value in unit_vec])
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM taste_profiles WHERE workspace_id = ? AND context = ?",
                (workspace_id, context),
            ).fetchone()
            if existing is None:
                latent = np.zeros(len(AXES), dtype=np.float64)
                uncertainty = np.ones(len(AXES), dtype=np.float64)
                connection.execute(
                    """
                    INSERT INTO taste_profiles (
                        workspace_id, context, latent_json, uncertainty_json,
                        seen_pairs_json, step, taste_32d_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        workspace_id,
                        context,
                        json.dumps(latent.tolist()),
                        json.dumps(uncertainty.tolist()),
                        "[]",
                        0,
                        encoded,
                        time.time(),
                    ),
                )
            else:
                connection.execute(
                    "UPDATE taste_profiles SET taste_32d_json = ?, updated_at = ? "
                    "WHERE workspace_id = ? AND context = ?",
                    (encoded, time.time(), workspace_id, context),
                )

    def anchor_taste_embedding(
        self,
        workspace_id: str,
        embedding: list[float] | np.ndarray,
        *,
        context: str = "general",
    ) -> list[float]:
        """Anchor workspace `(workspace_id, context)` to a unit-normalized 32-dim taste vector."""
        vector_array = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if vector_array.shape[0] != 32:
            raise ValueError(f"Expected 32-dim embedding, got shape {vector_array.shape}")
        unit_vec = _normalize_vector(vector_array)
        if unit_vec is None:
            raise ValueError("Cannot anchor a zero-norm embedding.")
        self._save_taste_32d(workspace_id, context, unit_vec)
        return [float(value) for value in unit_vec.tolist()]

    def _load_render_history(
        self,
        workspace_id: str,
        context: str,
        limit: int = 12,
    ) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT target, emb_32d_json, struct_stats_json, config_signature, created_at "
                "FROM render_history WHERE workspace_id = ? AND context = ? "
                "ORDER BY id DESC LIMIT ?",
                (workspace_id, context, int(limit)),
            ).fetchall()
        history: list[dict[str, object]] = []
        for row in rows:
            history.append(
                {
                    "target": str(row["target"]),
                    "emb_32d": list(json.loads(row["emb_32d_json"] or "[]")),
                    "struct_stats": list(json.loads(row["struct_stats_json"] or "[]")),
                    "config_signature": str(row["config_signature"] or ""),
                    "created_at": float(row["created_at"]),
                }
            )
        return history

    def _record_render_history(
        self,
        workspace_id: str,
        context: str,
        target: str,
        candidate_emb: np.ndarray | None,
        struct_stats: np.ndarray | None,
        config_signature: str = "",
    ) -> None:
        emb_encoded = json.dumps(
            [round(float(value), 6) for value in candidate_emb.tolist()]
            if candidate_emb is not None
            else []
        )
        stats_encoded = json.dumps(
            [round(float(value), 6) for value in struct_stats.tolist()]
            if struct_stats is not None
            else []
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO render_history (
                    workspace_id, context, target, emb_32d_json,
                    struct_stats_json, config_signature, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, context, target, emb_encoded, stats_encoded, config_signature, time.time()),
            )

    def _compute_session_maya_signals(
        self,
        workspace_id: str,
        context: str,
        candidate_emb: np.ndarray | None,
        struct_stats: np.ndarray | None,
        *,
        slop_score: float,
        maya_kappa: float,
    ) -> tuple[float, float, float]:
        """Compute real `(d_novel, rho_u, u_maya)` from exponentially decayed workspace history."""
        history = self._load_render_history(workspace_id, context, limit=12)
        if not history:
            u_maya = float(
                maya_utility_multiplicative(
                    d_novel=maya_kappa,
                    kappa_u=maya_kappa,
                    rho_t=slop_score,
                    rho_dot=0.0,
                    rho_u=0.0,
                )
            )
            return float(maya_kappa), 0.0, u_maya

        cand_stats_norm = _normalize_vector(struct_stats) if struct_stats is not None else None
        weighted_sim = 0.0
        total_weight = 0.0
        max_decayed_sim = 0.0
        ref_vectors: list[np.ndarray] = []

        for age, entry in enumerate(history):
            decay = 0.72**age
            sim: float | None = None
            hist_emb_raw = entry["emb_32d"]
            if candidate_emb is not None and isinstance(hist_emb_raw, list) and len(hist_emb_raw) == 32:
                hist_emb = _normalize_vector(np.array(hist_emb_raw, dtype=np.float64))
                if hist_emb is not None:
                    sim = float(np.clip(np.dot(candidate_emb, hist_emb), 0.0, 1.0))
                    ref_vectors.append(hist_emb)
            if sim is None and cand_stats_norm is not None:
                hist_stats_raw = entry["struct_stats"]
                if isinstance(hist_stats_raw, list) and len(hist_stats_raw) == len(cand_stats_norm):
                    hist_stats = _normalize_vector(np.array(hist_stats_raw, dtype=np.float64))
                    if hist_stats is not None:
                        sim = float(np.clip(np.dot(cand_stats_norm, hist_stats), 0.0, 1.0))
                        ref_vectors.append(hist_stats)
            if sim is not None:
                decayed_sim = decay * sim
                if decayed_sim > max_decayed_sim:
                    max_decayed_sim = decayed_sim
                weighted_sim += decayed_sim
                total_weight += decay

        mean_sim = (weighted_sim / total_weight) if total_weight > 0.0 else 0.0
        rho_u = float(np.clip(0.65 * max_decayed_sim + 0.35 * mean_sim, 0.0, 1.0))

        # Novelty distance from workspace history centroid in [0, 1].
        active_vec = candidate_emb if (candidate_emb is not None and ref_vectors and ref_vectors[0].shape == candidate_emb.shape) else cand_stats_norm
        if active_vec is not None and ref_vectors:
            same_dim = [vec for vec in ref_vectors if vec.shape == active_vec.shape]
            if same_dim:
                centroid = _normalize_vector(np.mean(np.vstack(same_dim), axis=0))
                if centroid is not None:
                    d_novel = float(np.clip(1.0 - float(np.dot(active_vec, centroid)), 0.0, 1.0))
                else:
                    d_novel = float(maya_kappa)
            else:
                d_novel = float(maya_kappa)
        else:
            d_novel = float(maya_kappa)

        u_maya = float(
            maya_utility_multiplicative(
                d_novel=d_novel,
                kappa_u=maya_kappa,
                rho_t=slop_score,
                rho_dot=0.0,
                rho_u=rho_u,
            )
        )
        return round(d_novel, 4), round(rho_u, 4), round(u_maya, 4)

    def _confidence(self, uncertainty: np.ndarray) -> float:
        mean_uncertainty = float(np.mean(np.clip(uncertainty, 0.0, 1.0)))
        return round(float(max(0.0, min(1.0, 1.0 - mean_uncertainty))), 4)

    def _template_payload(self, template: dict[str, object]) -> dict[str, object]:
        root = get_repo_root()
        html_path = (root / "fixtures" / "calibration" / str(template["file"])).resolve()
        return {
            "id": template["id"],
            "label": template["label"],
            "description": template["description"],
            "html_path": str(html_path),
            "style_vector": template["style_vector"],
            "tokens": template["tokens"],
            "saturation_prior": float(template.get("saturation_prior", 0.2)),
        }

    def next_pair(self, workspace_id: str, context: str = "general") -> dict[str, object]:
        """Select an unseen craft-matched A/B pair maximizing posterior uncertainty."""
        _, uncertainty, seen_pairs, step = self._load_profile(workspace_id, context)
        seen_set = set(seen_pairs)

        best_score = -1.0
        best_pair: tuple[dict[str, object], dict[str, object], str] | None = None
        var_diag = uncertainty**2

        for first_index in range(len(self.catalog)):
            for second_index in range(first_index + 1, len(self.catalog)):
                template_a = self.catalog[first_index]
                template_b = self.catalog[second_index]
                pair_key = f"{template_a['id']}__vs__{template_b['id']}"
                if pair_key in seen_set:
                    continue
                delta = _style_vector(template_a) - _style_vector(template_b)
                info_gain = float(np.sum((delta**2) * var_diag))
                # Encourage probing distinct dominant axes during early steps.
                weighted_delta = np.abs(delta) * uncertainty
                axis_index = int(np.argmax(weighted_delta))
                axis_bonus = 0.05 if step < len(AXES) and axis_index == (step % len(AXES)) else 0.0
                score = info_gain + axis_bonus
                if score > best_score:
                    best_score = score
                    best_pair = (template_a, template_b, AXES[axis_index])

        if best_pair is None:
            # All pairs seen: reset seen set so caller can keep refining.
            seen_pairs = []
            template_a, template_b = self.catalog[0], self.catalog[1]
            axis_probe = AXES[0]
        else:
            template_a, template_b, axis_probe = best_pair

        pair_id = f"{template_a['id']}__vs__{template_b['id']}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO pending_pairs (
                    pair_id, workspace_id, context, option_a, option_b, axis_probe, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pair_id,
                    workspace_id,
                    context,
                    str(template_a["id"]),
                    str(template_b["id"]),
                    axis_probe,
                    time.time(),
                ),
            )

        return {
            "workspace_id": workspace_id,
            "context": context,
            "pair_id": pair_id,
            "step": step + 1,
            "recommended_steps": RECOMMENDED_STEPS,
            "axis_probe": axis_probe,
            "confidence": self._confidence(uncertainty),
            "option_a": self._template_payload(template_a),
            "option_b": self._template_payload(template_b),
        }

    def record_choice(
        self,
        workspace_id: str,
        pair_id: str,
        winner: str,
        *,
        context: str = "general",
        note: str = "",
    ) -> dict[str, object]:
        """Update workspace taste vector `z_{u,c}` and shrink uncertainty."""
        normalized_winner = str(winner).strip().lower()
        if normalized_winner not in ("a", "b", "tie"):
            raise ValueError("winner must be one of: 'a', 'b', 'tie'")

        with self._connect() as connection:
            pending = connection.execute(
                "SELECT option_a, option_b FROM pending_pairs WHERE pair_id = ?",
                (pair_id,),
            ).fetchone()
        if pending is not None:
            id_a = str(pending["option_a"])
            id_b = str(pending["option_b"])
        elif "__vs__" in pair_id:
            id_a, id_b = pair_id.split("__vs__", 1)
        else:
            raise ValueError(f"Unknown pair_id: {pair_id}")

        if id_a not in self.catalog_by_id or id_b not in self.catalog_by_id:
            raise ValueError(f"Pair references unknown templates: {pair_id}")

        vec_a = _style_vector(self.catalog_by_id[id_a])
        vec_b = _style_vector(self.catalog_by_id[id_b])
        delta = vec_a - vec_b

        latent, uncertainty, seen_pairs, step = self._load_profile(workspace_id, context)
        if normalized_winner == "a":
            step_vector = delta
            learning_rate = 0.45
        elif normalized_winner == "b":
            step_vector = -delta
            learning_rate = 0.45
        else:
            step_vector = np.zeros_like(delta)
            learning_rate = 0.0

        # Online Bayesian-style update with gentle bounding into [-1, 1].
        latent = np.clip(latent + learning_rate * (uncertainty**2) * step_vector, -1.0, 1.0)
        shrink_factor = 1.0 + 0.55 * (np.abs(delta) ** 2)
        uncertainty = np.clip(uncertainty / np.sqrt(shrink_factor), 0.12, 1.0)

        canonical_key = f"{id_a}__vs__{id_b}"
        if canonical_key not in seen_pairs:
            seen_pairs.append(canonical_key)
        step += 1

        self._save_profile(workspace_id, context, latent, uncertainty, seen_pairs, step)
        has_taste_32d = self._load_taste_32d(workspace_id, context) is not None
        if normalized_winner in ("a", "b") and id_a in self.exemplar_embeddings and id_b in self.exemplar_embeddings:
            emb_a = np.array(self.exemplar_embeddings[id_a]["taste_embedding"], dtype=np.float64)
            emb_b = np.array(self.exemplar_embeddings[id_b]["taste_embedding"], dtype=np.float64)
            if emb_a.shape[0] == 32 and emb_b.shape[0] == 32:
                delta_32 = (emb_a - emb_b) if normalized_winner == "a" else (emb_b - emb_a)
                current_32 = self._load_taste_32d(workspace_id, context)
                updated_32 = delta_32 if current_32 is None else (current_32 + 0.5 * delta_32)
                self._save_taste_32d(workspace_id, context, updated_32)
                has_taste_32d = self._load_taste_32d(workspace_id, context) is not None

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO taste_choices (
                    workspace_id, context, pair_id, option_a, option_b, winner, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, context, canonical_key, id_a, id_b, normalized_winner, note.strip(), time.time()),
            )

        confidence = self._confidence(uncertainty)
        return {
            "workspace_id": workspace_id,
            "context": context,
            "pair_id": canonical_key,
            "winner": normalized_winner,
            "step": step,
            "recommended_steps": RECOMMENDED_STEPS,
            "converged": step >= RECOMMENDED_STEPS or confidence >= 0.72,
            "confidence": confidence,
            "has_taste_32d": has_taste_32d,
            "taste_vector": {axis: round(float(latent[i]), 4) for i, axis in enumerate(AXES)},
            "uncertainty": {axis: round(float(uncertainty[i]), 4) for i, axis in enumerate(AXES)},
        }

    def export_brief(
        self,
        workspace_id: str,
        context: str = "general",
        dials: dict[str, float] | None = None,
    ) -> dict[str, object]:
        """Export concrete design tokens, low-saturation exemplars, and anti-slop rules."""
        latent, uncertainty, _, step = self._load_profile(workspace_id, context)
        active_dials = dict(dials or {})
        target = latent.copy()
        if "density" in active_dials:
            target[0] = float(np.clip(active_dials["density"], -1.0, 1.0))
        if "warmth" in active_dials:
            target[1] = float(np.clip(active_dials["warmth"], -1.0, 1.0))
        if "expressiveness" in active_dials:
            target[2] = float(np.clip(active_dials["expressiveness"], -1.0, 1.0))
        maya_kappa = float(np.clip(active_dials.get("maya_kappa", 0.45), 0.0, 1.0))
        anti_slop_eta = float(np.clip(active_dials.get("anti_slop_eta", 0.80), 0.0, 1.0))
        target[5] = (maya_kappa * 2.0) - 1.0

        target_norm = np.linalg.norm(target)
        scored_templates: list[tuple[float, dict[str, object]]] = []
        for template in self.catalog:
            vec = _style_vector(template)
            vec_norm = np.linalg.norm(vec)
            if target_norm > 1e-6 and vec_norm > 1e-6:
                alignment = float(np.dot(target, vec) / (target_norm * vec_norm))
            else:
                alignment = 0.0
            sat_prior = float(template.get("saturation_prior", 0.2))
            combined = alignment - 0.35 * anti_slop_eta * sat_prior
            scored_templates.append((combined, template))

        scored_templates.sort(key=lambda pair: pair[0], reverse=True)
        top_exemplars = [self._template_payload(item[1]) for item in scored_templates[:2]]
        primary_tokens = dict(top_exemplars[0]["tokens"])

        anti_slop_rules = [
            "Avoid default Tailwind indigo/purple gradients (#6366f1, #8b5cf6, #a855f7) unless explicitly requested.",
            "Avoid cloning a centered hero + pill badge + 3-column rounded shadow card grid across unrelated briefs.",
            "Maintain WCAG AA contrast (>= 4.5:1 body, >= 3:1 large text) and zero element overlap or overflow.",
            "Keep interactive controls >= 32px target height with accessible labels and aligned sibling dimensions.",
        ]
        if anti_slop_eta >= 0.7:
            anti_slop_rules.append("Prefer hairline tonal shifts and spacing rhythm over drop shadows and glassmorphism.")
        if anti_slop_eta >= 0.5:
            anti_slop_rules.append(
                "Avoid decorative eyebrow/kicker labels above headlines, floating status chips/pills, and pulsing dots."
            )
            anti_slop_rules.append(
                "Keep UI copy concise and direct; avoid AI buzzwords (seamless, elevate, supercharge, unleash, delve) and formulaic 'not just X, it's Y' phrases."
            )

        profile_dict = {axis: round(float(target[i]), 4) for i, axis in enumerate(AXES)}
        canon_references: list[dict[str, object]] = []
        target_32d = self._load_taste_32d(workspace_id, context)
        if target_32d is None:
            top_id = str(top_exemplars[0]["id"])
            if top_id in self.exemplar_embeddings:
                target_32d = _normalize_vector(
                    np.array(self.exemplar_embeddings[top_id]["taste_embedding"], dtype=np.float64)
                )
        if self.m_canon and target_32d is not None:
            ranked_canon: list[tuple[float, dict[str, object]]] = []
            for site in self.m_canon:
                site_vec = _normalize_vector(np.array(site.get("taste_embedding", []), dtype=np.float64))
                if site_vec is None or site_vec.shape[0] != 32:
                    continue
                slop_val = float(site.get("slop_prob", 0.5))
                sim = float(np.dot(target_32d, site_vec)) - 0.30 * slop_val
                ranked_canon.append((sim, site))
            ranked_canon.sort(key=lambda pair: pair[0], reverse=True)
            for _, site in ranked_canon[:2]:
                canon_references.append(
                    {
                        "id": site["id"],
                        "label": site["label"],
                        "url": site["url"],
                        "designer": site["designer"],
                        "v_det": site["v_det"],
                        "slop_prob": site["slop_prob"],
                    }
                )

        prompt_summary = (
            f"Design context: {context}. "
            f"Reference direction: {top_exemplars[0]['label']} (secondary: {top_exemplars[1]['label']}). "
            f"Tokens: bg={primary_tokens['bg']}, fg={primary_tokens['fg']}, "
            f"accent={primary_tokens['accent']}, font={primary_tokens['font_display']}, "
            f"radius={primary_tokens['radius']}. "
            f"Constraints: {'; '.join(anti_slop_rules[:3])}"
        )

        history = self._load_render_history(workspace_id, context, limit=12)
        avoid_signatures = [str(item["config_signature"]) for item in history if item.get("config_signature")]
        grammar_seed = step + len(history)
        creative_grammar = sample_design_attributes(
            seed=grammar_seed,
            avoid_signatures=avoid_signatures,
            taste_vector=profile_dict,
            anti_slop_eta=anti_slop_eta,
        )
        fallback_pool = [self._template_payload(item[1]) for item in scored_templates[:4]]
        multi_ref_blend = build_multi_ref_blend(
            top_exemplars=top_exemplars,
            canon_references=canon_references,
            system_anchor_tokens=primary_tokens,
            context=context,
            fallback_pool=fallback_pool,
        )

        brief_payload: dict[str, object] = {
            "workspace_id": workspace_id,
            "context": context,
            "step": step,
            "confidence": self._confidence(uncertainty),
            "taste_vector": profile_dict,
            "dials": {
                "maya_kappa": maya_kappa,
                "anti_slop_eta": anti_slop_eta,
            },
            "tokens": primary_tokens,
            "exemplars": top_exemplars,
            "creative_grammar": creative_grammar,
            "multi_ref_blend": multi_ref_blend,
            "anti_slop_rules": anti_slop_rules,
            "prompt_brief": prompt_summary,
        }
        if canon_references:
            brief_payload["canon_references"] = canon_references
        return brief_payload

    def score_render(
        self,
        workspace_id: str,
        html_or_url: str,
        context: str = "general",
        *,
        loupe_bin: str | None = None,
        use_neural: bool = True,
        reference_png: str | None = None,
        save_proof_dir: str | None = None,
        max_words: int = 380,
        record_history: bool = True,
        avoid_aspects: list[str] | None = None,
    ) -> dict[str, object]:
        """Run `loupe` and optionally score rendered pixels with `PlanishUIEnsemble`."""
        target = str(html_or_url).strip()
        is_url = target.startswith(("http://", "https://"))
        resolved_loupe = _resolve_loupe_command(loupe_bin)
        if resolved_loupe is None:
            return {
                "workspace_id": workspace_id,
                "context": context,
                "target": target,
                "loupe_available": False,
                "error": "loupe binary not found. Set LOUPE_BIN or install @codepawlhq/loupe.",
            }

        neural_enabled = bool(use_neural) and os.environ.get("PLANISH_DISABLE_NEURAL", "") != "1"
        need_proof = neural_enabled or bool(save_proof_dir) or bool(reference_png)
        flag = "--url" if is_url else "--file"

        with tempfile.TemporaryDirectory(prefix="planish_loupe_") as temp_proof_str:
            if save_proof_dir:
                proof_dir = Path(save_proof_dir).expanduser().resolve()
                proof_dir.mkdir(parents=True, exist_ok=True)
            else:
                proof_dir = Path(temp_proof_str)
            command = [
                *resolved_loupe,
                flag,
                target,
                "--no-crawl",
                "--viewports",
                "desktop",
                "--format",
                "json",
            ]
            if need_proof:
                command.extend(["--proof", str(proof_dir), "--themes", "light", "--dpr", "1", "--wait", "600"])
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=45,
                )
            except subprocess.TimeoutExpired:
                return {
                    "workspace_id": workspace_id,
                    "context": context,
                    "target": target,
                    "loupe_available": True,
                    "error": "loupe timed out after 45s.",
                }

            raw_stdout = completed.stdout.strip()
            if not raw_stdout:
                return {
                    "workspace_id": workspace_id,
                    "context": context,
                    "target": target,
                    "loupe_available": True,
                    "error": f"loupe returned empty stdout: {completed.stderr[:240]}",
                }
            payload = json.loads(raw_stdout)
            craft = compute_loupe_vdet(payload)
            v_det = float(craft["v_det"])

            brief = self.export_brief(workspace_id, context)
            html_path = Path(target) if (not is_url and Path(target).is_file()) else None
            desktop_png = proof_dir / "desktop-light.png"
            neural_payload: dict[str, object] | None = None
            scoring_mode = "heuristic_fallback"
            slop_score = 0.25
            f_craft = v_det
            u_taste = 0.5
            unc_penalty = 0.0
            candidate_emb: np.ndarray | None = None

            if neural_enabled and desktop_png.is_file():
                from planish.inference import get_ui_scorer

                scorer = get_ui_scorer()
                if scorer.load():
                    neural_result = scorer.score_image(desktop_png, html_path=html_path)
                    craft_pred = float(neural_result["craft_pred"])
                    craft_uncertainty = float(neural_result["craft_uncertainty"])
                    slop_score = float(neural_result["slop_prob"])
                    f_craft = 0.70 * v_det + 0.30 * craft_pred
                    unc_penalty = 0.25 * craft_uncertainty

                    candidate_emb = _normalize_vector(np.array(neural_result["taste_embedding"], dtype=np.float64))
                    exemplar = dict(brief["exemplars"][0])
                    exemplar_id = str(exemplar["id"])
                    exemplar_html = Path(str(exemplar["html_path"]))
                    exemplar_png = (
                        get_repo_root() / "data" / "aescode_slice" / "proofs" / f"cal_{exemplar_html.stem}" / "desktop-light.png"
                    )
                    target_emb: np.ndarray | None = self._load_taste_32d(workspace_id, context)
                    taste_target_source = "fallback_default"
                    if target_emb is not None:
                        taste_target_source = "workspace_32d"
                    elif exemplar_id in self.exemplar_embeddings:
                        bundled_vec = self.exemplar_embeddings[exemplar_id].get("taste_embedding", [])
                        target_emb = _normalize_vector(np.array(bundled_vec, dtype=np.float64))
                        if target_emb is not None:
                            taste_target_source = "bundled_exemplar"
                    elif exemplar_png.is_file():
                        target_emb = _normalize_vector(
                            np.array(
                                scorer.get_cached_taste_embedding(exemplar_png, html_path=exemplar_html),
                                dtype=np.float64,
                            )
                        )
                        if target_emb is not None:
                            taste_target_source = "local_proof"

                    if candidate_emb is not None and target_emb is not None and target_emb.shape[0] == candidate_emb.shape[0]:
                        u_taste = float(np.clip(0.5 * (1.0 + float(np.dot(candidate_emb, target_emb))), 0.0, 1.0))

                    scoring_mode = "neural_ensemble"
                    neural_payload = {
                        "craft_pred": round(craft_pred, 4),
                        "craft_uncertainty": round(craft_uncertainty, 4),
                        "slop_prob": round(slop_score, 4),
                        "human_taste_loaded": bool(neural_result.get("human_taste_loaded", False)),
                        "taste_target_source": taste_target_source,
                        "device": str(neural_result["device"]),
                    }

            anti_slop_audit: dict[str, object] | None = None
            html_raw = ""
            if html_path is not None and html_path.is_file():
                html_raw = html_path.read_text(encoding="utf-8", errors="replace")
                anti_slop_audit = audit_ui_slop(html_raw, max_words=max_words)

            persisted_draft_png: str | None = None
            if save_proof_dir and desktop_png.is_file():
                persisted_draft_png = str(desktop_png)

            visual_diff_packet: dict[str, object] | None = None
            if reference_png or save_proof_dir:
                visual_diff_packet = build_visual_diff_packet(
                    html_text=html_raw,
                    draft_png_path=persisted_draft_png,
                    reference_png_path=str(Path(reference_png).expanduser().resolve()) if reference_png else None,
                    loupe_payload=payload,
                    max_words=max_words,
                )

            html_stats: np.ndarray | None = None
            if html_path is not None and html_path.is_file():
                html_stats = extract_html_structural_stats(html_path)
            if scoring_mode != "neural_ensemble" and html_stats is not None:
                # stats: [cards, badges, gradient, col_3_grid, centered_hero, ...]
                struct_slop = float(np.clip(0.5 * html_stats[3] + 0.3 * html_stats[0] + 0.2 * html_stats[4], 0.0, 1.0))
                surf_slop = float(np.clip(0.6 * html_stats[2] + 0.4 * html_stats[1], 0.0, 1.0))
                slop_score = float(fuse_dual_density(struct_slop, surf_slop, mode="weighted", weight_struct=0.65))

            maya_kappa = float(brief["dials"]["maya_kappa"])  # type: ignore[index]
            d_novel, rho_u, u_maya = self._compute_session_maya_signals(
                workspace_id,
                context,
                candidate_emb,
                html_stats,
                slop_score=slop_score,
                maya_kappa=maya_kappa,
            )
            if record_history:
                grammar_sig = ""
                if isinstance(brief.get("creative_grammar"), dict):
                    grammar_sig = str(brief["creative_grammar"].get("signature", ""))
                self._record_render_history(
                    workspace_id,
                    context,
                    target,
                    candidate_emb,
                    html_stats,
                    config_signature=grammar_sig,
                )
            total_score = float(monotonic_lexicographic_score(f_craft, u_taste, u_maya, tau_c=0.75) - unc_penalty)

        craft_repairs = [
            f"Fix {count} `{kind}` finding(s) reported by loupe."
            for kind, count in dict(craft["finding_counts"]).items()
        ]
        typed_rubric_report = build_typed_taste_rubrics(
            taste_vector=dict(brief["taste_vector"]),  # type: ignore[arg-type]
            html_stats=html_stats,
            brief=brief,
            slop_score=slop_score,
            ux_failures=0,
            avoid_aspects=avoid_aspects,
        )
        taste_shifts = list(typed_rubric_report["taste_shifts"])  # type: ignore[arg-type]
        slop_repulsions = (
            ["High template/gradient cliché score detected; diverge from centered 3-card gradient SaaS layout."]
            if slop_score >= 0.55
            else []
        )
        if anti_slop_audit is not None:
            slop_repulsions.extend(list(anti_slop_audit["repairs"]))

        scores_payload: dict[str, object] = {
            "total_monotonic": round(total_score, 4),
            "v_det_craft": round(v_det, 4),
            "u_taste_proxy": round(u_taste, 4),
            "u_maya_anti_slop": round(u_maya, 4),
            "d_novel": round(d_novel, 4),
            "rho_u": round(rho_u, 4),
            "maya_kappa": round(maya_kappa, 4),
            "slop_density_prior": round(slop_score, 4),
        }
        if anti_slop_audit is not None:
            scores_payload["anti_slop_det_penalty"] = anti_slop_audit["ui_slop_penalty"]

        result: dict[str, object] = {
            "workspace_id": workspace_id,
            "context": context,
            "target": target,
            "loupe_available": True,
            "scoring_mode": scoring_mode,
            "scores": scores_payload,
            "craft": craft,
            "critique": {
                "craft_repairs": craft_repairs,
                "taste_shifts": taste_shifts,
                "slop_repulsions": slop_repulsions,
                "selected_rubric": typed_rubric_report["selected_rubric"],
                "typed_rubrics": typed_rubric_report["typed_rubrics"],
            },
        }
        if anti_slop_audit is not None:
            result["anti_slop"] = anti_slop_audit
        if visual_diff_packet is not None:
            result["artifacts"] = {
                "draft_png": persisted_draft_png,
                "reference_png": str(Path(reference_png).expanduser().resolve()) if reference_png else None,
            }
            result["visual_diff"] = visual_diff_packet
        if neural_payload is not None:
            result["neural"] = neural_payload
        return result


def _resolve_loupe_command(explicit_bin: str | None = None) -> list[str] | None:
    candidate = explicit_bin or os.environ.get("LOUPE_BIN", "").strip()
    if candidate:
        if candidate.endswith((".mjs", ".js")):
            node_path = shutil.which("node")
            if node_path and Path(candidate).exists():
                return [node_path, candidate]
        elif Path(candidate).exists():
            return [candidate]
    on_path = shutil.which("loupe")
    if on_path:
        return [on_path]
    return None
