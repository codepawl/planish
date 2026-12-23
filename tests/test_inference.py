"""Tests for checkpoint resolution and optional runtime neural inference."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from planish.calibration import TasteStore
from planish.hub import resolve_checkpoint
from planish.inference import PlanishUIScorer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resolve_checkpoint_prefers_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ckpt = tmp_path / "custom_head.safetensors"
    fake_ckpt.write_bytes(b"stub")
    monkeypatch.setenv("PLANISH_CHECKPOINT", str(fake_ckpt))
    status = resolve_checkpoint("nonexistent.safetensors", allow_download=False)
    assert status.checkpoint_available is True
    assert status.checkpoint_path == str(fake_ckpt.resolve())


def test_score_render_heuristic_fallback_without_neural(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_loupe = tmp_path / "fake_loupe.py"
    fake_loupe.write_text(
        "import json\n"
        "print(json.dumps({'findings': [], 'warnings': []}))\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "loupe_wrap.cmd" if sys.platform == "win32" else tmp_path / "loupe_wrap.sh"
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\n"{sys.executable}" "{fake_loupe}"\n', encoding="utf-8")
    else:
        wrapper.write_text(f'#!/bin/sh\n"{sys.executable}" "{fake_loupe}"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    sample_html = tmp_path / "page.html"
    sample_html.write_text("<html><body><h1>Clean Page</h1></body></html>", encoding="utf-8")
    store = TasteStore(db_path=tmp_path / "state.db")
    monkeypatch.setenv("PLANISH_DISABLE_NEURAL", "1")
    result = store.score_render("ws-test", str(sample_html), loupe_bin=str(wrapper), use_neural=False)
    assert result["loupe_available"] is True
    assert result["scoring_mode"] == "heuristic_fallback"
    assert "neural" not in result
    assert 0.0 <= float(result["scores"]["v_det_craft"]) <= 1.0


def test_neural_scorer_smoke_on_real_checkpoint() -> None:
    ckpt_path = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
    cal_proofs = sorted((REPO_ROOT / "data" / "aescode_slice" / "proofs").glob("cal_*/desktop-light.png"))
    aes_proofs = sorted((REPO_ROOT / "data" / "aescode_slice" / "proofs").glob("aes_web_*/desktop-light.png"))
    if not ckpt_path.is_file() or not cal_proofs or not aes_proofs:
        pytest.skip("Local Phase 2A checkpoint or rendered proof cache not present.")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    scorer = PlanishUIScorer()
    assert scorer.load(ckpt_path) is True
    cal_name = cal_proofs[0].parent.name[4:]
    cal_html = REPO_ROOT / "fixtures" / "calibration" / f"{cal_name}.html"
    aes_html = REPO_ROOT / "data" / "aescode_slice" / "pages" / f"{aes_proofs[0].parent.name}.html"

    clean_score = scorer.score_image(cal_proofs[0], html_path=cal_html)
    slop_score = scorer.score_image(aes_proofs[0], html_path=aes_html)

    assert len(clean_score["taste_embedding"]) == 32
    assert len(slop_score["taste_embedding"]) == 32
    for payload in (clean_score, slop_score):
        assert 0.0 <= float(payload["craft_pred"]) <= 1.0
        assert 0.0 <= float(payload["slop_prob"]) <= 1.0
        assert float(payload["craft_uncertainty"]) >= 0.0
    assert float(slop_score["slop_prob"]) > float(clean_score["slop_prob"])


def test_dual_checkpoint_human_taste_smoke() -> None:
    primary_ckpt = REPO_ROOT / "data" / "artifacts" / "planish_ui_permissive.safetensors"
    human_ckpt = REPO_ROOT / "data" / "artifacts" / "planish_ui_human_taste.safetensors"
    cal_proofs = sorted((REPO_ROOT / "data" / "aescode_slice" / "proofs").glob("cal_*/desktop-light.png"))
    if not primary_ckpt.is_file() or not human_ckpt.is_file() or not cal_proofs:
        pytest.skip("Local dual checkpoints or rendered proof cache not present.")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")

    scorer = PlanishUIScorer()
    assert scorer.load() is True
    cal_name = cal_proofs[0].parent.name[4:]
    cal_html = REPO_ROOT / "fixtures" / "calibration" / f"{cal_name}.html"
    result = scorer.score_image(cal_proofs[0], html_path=cal_html)
    assert result["human_taste_loaded"] is True
    assert len(result["taste_embedding"]) == 32
    assert len(result["style_embedding"]) == 32
    assert result["taste_embedding"] != result["style_embedding"]
