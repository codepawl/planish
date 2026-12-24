"""Tests for MSR creative grammar, multi-reference System Anchor blend, real U_MAYA, and RubSE rubrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from planish.calibration import TasteStore
from planish.creative_grammar import (
    AXIS_ORDER,
    DESIGN_ATTRIBUTES,
    RUBSE_ASPECTS,
    build_multi_ref_blend,
    build_typed_taste_rubrics,
    compute_attribute_vendi_score,
    sample_design_attributes,
)


def _make_fake_loupe(tmp_path: Path) -> Path:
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
    return wrapper


def test_sample_design_attributes_respects_incompatibilities() -> None:
    blocked_pairs: set[tuple[str, str]] = set()
    for options in DESIGN_ATTRIBUTES.values():
        for option in options:
            opt_id = str(option["id"])
            for target in option.get("incompatible_with", ()):
                blocked_pairs.add((opt_id, str(target)))
                blocked_pairs.add((str(target), opt_id))

    for seed in range(30):
        sampled = sample_design_attributes(seed=seed, taste_vector={"density": 0.4, "novelty": 0.5})
        assert sampled["constraints_satisfied"] is True
        attrs = sampled["attributes"]
        assert isinstance(attrs, dict)
        chosen_ids = [str(attrs[axis]["id"]) for axis in AXIS_ORDER]
        for first_idx in range(len(chosen_ids)):
            for second_idx in range(first_idx + 1, len(chosen_ids)):
                assert (chosen_ids[first_idx], chosen_ids[second_idx]) not in blocked_pairs


def test_attribute_vendi_score_beats_static_repeat() -> None:
    repeated = [sample_design_attributes(seed=1) for _ in range(12)]
    assert compute_attribute_vendi_score(repeated) == 1.0

    avoided: list[str] = []
    varied: list[dict[str, object]] = []
    for seed in range(12):
        config = sample_design_attributes(seed=seed * 7 + 3, avoid_signatures=avoided)
        varied.append(config)
        avoided.append(str(config["signature"]))

    vendi_varied = compute_attribute_vendi_score(varied)
    assert vendi_varied > 3.0


def test_multi_ref_blend_assigns_three_disjoint_channels() -> None:
    blend = build_multi_ref_blend(
        top_exemplars=[
            {"id": "ex_1", "label": "Swiss Grid", "html_path": "/a.html"},
            {"id": "ex_2", "label": "Warm Studio", "html_path": "/b.html"},
        ],
        canon_references=[
            {"id": "ref_linear", "label": "Linear", "url": "https://linear.app"},
            {"id": "ref_stripe", "label": "Stripe", "url": "https://stripe.com"},
        ],
        system_anchor_tokens={
            "bg": "#ffffff",
            "fg": "#111114",
            "accent": "#0055ff",
            "font_display": "Inter",
            "radius": "6px",
        },
        context="developer tool",
    )
    assert int(blend["unique_reference_count"]) == 3
    assignments = list(blend["channel_assignments"])
    assert len(assignments) == 3
    assert len({entry["channel"] for entry in assignments}) == 3
    assert blend["system_anchor"] == {
        "bg": "#ffffff",
        "fg": "#111114",
        "accent": "#0055ff",
        "font_display": "Inter",
        "radius": "6px",
    }
    assert "5 seconds" in str(blend["glance_test_5s"])


def test_real_maya_session_memory_penalizes_repeated_layout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PLANISH_DISABLE_NEURAL", "1")
    wrapper = _make_fake_loupe(tmp_path)
    store = TasteStore(db_path=tmp_path / "state.db")

    repeated_html = tmp_path / "saas_cards.html"
    repeated_html.write_text(
        """<!DOCTYPE html><html><head><style>
        .hero { text-align: center; background: linear-gradient(90deg, #6366f1, #8b5cf6); }
        .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
        .card { border-radius: 16px; padding: 20px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
        </style></head><body><div class="hero"><span class="badge">New</span><h1>Tool</h1></div>
        <div class="grid"><div class="card">A</div><div class="card">B</div><div class="card">C</div></div>
        </body></html>""",
        encoding="utf-8",
    )
    distinct_html = tmp_path / "editorial_doc.html"
    distinct_html.write_text(
        """<!DOCTYPE html><html><body><article><h1>Manual</h1>
        <p>Plain editorial specification with zero cards or gradients.</p>
        <table><thead><tr><th>Key</th><th>Value</th></tr></thead><tbody><tr><td>A</td><td>1</td></tr></tbody></table>
        </article></body></html>""",
        encoding="utf-8",
    )

    first = store.score_render("ws-maya", str(repeated_html), loupe_bin=str(wrapper), use_neural=False)
    second = store.score_render("ws-maya", str(repeated_html), loupe_bin=str(wrapper), use_neural=False)
    third = store.score_render("ws-maya", str(distinct_html), loupe_bin=str(wrapper), use_neural=False)

    assert float(first["scores"]["rho_u"]) == 0.0
    assert float(second["scores"]["rho_u"]) > 0.5
    assert float(second["scores"]["u_maya_anti_slop"]) < float(first["scores"]["u_maya_anti_slop"])
    assert float(third["scores"]["rho_u"]) < float(second["scores"]["rho_u"])
    assert float(third["scores"]["u_maya_anti_slop"]) > float(second["scores"]["u_maya_anti_slop"])

    brief = store.export_brief("ws-maya", "general")
    assert "creative_grammar" in brief
    assert "multi_ref_blend" in brief
    assert int(brief["multi_ref_blend"]["unique_reference_count"]) >= 3


def test_typed_taste_rubrics_rotate_with_avoid_aspects() -> None:
    import numpy as np

    stats = np.array([0.6, 0.4, 0.8, 0.9, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    brief = {"tokens": {"bg": "#ffffff", "accent": "#111114", "font_display": "Inter"}, "exemplars": [{"label": "Swiss"}]}
    first = build_typed_taste_rubrics({"density": -0.5, "warmth": 0.2}, stats, brief, slop_score=0.6, ux_failures=2)
    assert list(first["aspects"]) == list(RUBSE_ASPECTS)
    first_aspect = str(first["selected_rubric"]["aspect"])
    assert first_aspect == "completeness"

    second = build_typed_taste_rubrics(
        {"density": -0.5, "warmth": 0.2},
        stats,
        brief,
        slop_score=0.6,
        ux_failures=2,
        avoid_aspects=[first_aspect],
    )
    assert str(second["selected_rubric"]["aspect"]) != first_aspect
    assert len(list(second["taste_shifts"])) == 3
