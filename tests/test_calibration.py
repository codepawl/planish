"""Tests for active calibration store, brief export, and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

from planish.calibration import AXES, TasteStore, load_catalog


def test_catalog_has_twelve_distinct_templates() -> None:
    catalog = load_catalog()
    assert len(catalog) == 12
    ids = {str(item["id"]) for item in catalog}
    assert len(ids) == 12
    for item in catalog:
        vector = item["style_vector"]
        for axis in AXES:
            assert -1.0 <= float(vector[axis]) <= 1.0


def test_calibration_active_pairs_update_and_persist(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = TasteStore(db_path=db_path)

    seen_pairs: set[str] = set()
    prev_conf = 0.0
    for step in range(1, 7):
        pair = store.next_pair("ws-demo", "portfolio")
        assert pair["step"] == step
        assert pair["pair_id"] not in seen_pairs
        seen_pairs.add(str(pair["pair_id"]))
        assert Path(str(pair["option_a"]["html_path"])).is_file()
        assert Path(str(pair["option_b"]["html_path"])).is_file()

        result = store.record_choice("ws-demo", str(pair["pair_id"]), "a", context="portfolio", note="cleaner")
        assert result["step"] == step
        assert float(result["confidence"]) > prev_conf
        prev_conf = float(result["confidence"])

    # Reload from SQLite and verify state survives restarts.
    reloaded = TasteStore(db_path=db_path)
    brief = reloaded.export_brief("ws-demo", "portfolio", dials={"maya_kappa": 0.6, "anti_slop_eta": 0.9})
    assert brief["step"] == 6
    assert len(brief["exemplars"]) == 2
    assert "oklch(" in str(brief["tokens"]["bg"])
    assert len(brief["anti_slop_rules"]) >= 4
    assert "portfolio" in str(brief["prompt_brief"])


def test_score_render_handles_missing_loupe_cleanly(tmp_path: Path) -> None:
    store = TasteStore(db_path=tmp_path / "state.db")
    missing = store.score_render("ws-demo", "http://127.0.0.1:9999", loupe_bin=str(tmp_path / "nope"))
    assert missing["loupe_available"] is False
    assert "error" in missing


def test_taste_32d_choice_anchor_and_canon_brief(tmp_path: Path) -> None:
    import json

    import numpy as np

    store_base = TasteStore(db_path=tmp_path / "base.db")
    if not store_base.exemplar_embeddings:
        return

    canon_path = tmp_path / "m_canon.json"
    first_id = str(store_base.catalog[0]["id"])
    first_vec = list(store_base.exemplar_embeddings[first_id]["taste_embedding"])
    canon_path.write_text(
        json.dumps(
            {
                "sites": [
                    {
                        "id": "demo_frontier",
                        "label": "Demo Frontier",
                        "url": "https://example.com",
                        "designer": "Demo Designer",
                        "v_det": 1.0,
                        "slop_prob": 0.05,
                        "taste_embedding": first_vec,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    store = TasteStore(db_path=tmp_path / "state32.db", m_canon_path=canon_path)
    pair = store.next_pair("ws-32", "product")
    recorded = store.record_choice("ws-32", str(pair["pair_id"]), "a", context="product")
    assert recorded["has_taste_32d"] is True

    anchored = store.anchor_taste_embedding("ws-32", first_vec, context="anchored")
    assert len(anchored) == 32
    assert abs(float(np.linalg.norm(np.array(anchored))) - 1.0) < 1e-4

    brief = store.export_brief("ws-32", "anchored")
    assert "canon_references" in brief
    assert brief["canon_references"][0]["id"] == "demo_frontier"
