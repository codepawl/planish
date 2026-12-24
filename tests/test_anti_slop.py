"""Unit tests for deterministic UI and LLM text anti-slop auditing."""

from __future__ import annotations

from pathlib import Path

from planish.anti_slop import audit_text_slop, audit_ui_slop
from planish.calibration import TasteStore


def test_audit_text_slop_flags_cliches_and_passes_direct_prose() -> None:
    sloppy = (
        "Certainly! In today's fast-paced world, we seamlessly elevate your workflow. "
        "This is not just a dashboard, it's a game-changer \u2014 unlock the power of "
        "holistic synergy \u2014 built for modern teams."
    )
    sloppy_result = audit_text_slop(sloppy)
    assert float(sloppy_result["text_slop_score"]) >= 0.65
    assert int(sloppy_result["contrast_hits"]) >= 1
    assert int(sloppy_result["opener_hits"]) >= 1
    assert len(list(sloppy_result["buzzword_hits"])) >= 4
    assert list(sloppy_result["repairs"])

    direct = (
        "The server returned 502 after the upstream worker ran out of memory. "
        "Raising the container limit to 2 GB fixed the crash on load."
    )
    direct_result = audit_text_slop(direct)
    assert float(direct_result["text_slop_score"]) == 0.0
    assert list(direct_result["repairs"]) == []


def test_audit_ui_slop_catches_eyebrows_pills_pulse_and_verbosity() -> None:
    body_words = " ".join(["latency"] * 430)
    sloppy_html = f"""<!DOCTYPE html>
    <html><head><style>
      .pill {{ border-radius: 999px; background: linear-gradient(90deg, #6366f1, #8b5cf6); }}
      .dot {{ animation: pulse 2s infinite; }}
      .box {{ box-shadow: 0 2px 4px black; box-shadow: 0 4px 8px black; box-shadow: 0 6px 12px black; box-shadow: 0 8px 16px black; }}
    </style></head><body>
      <span class="eyebrow">01 // NEXT-GEN PLATFORM</span>
      <h1>Seamlessly elevate your stack</h1>
      <span class="pill">New Beta</span>
      <span class="badge">Live</span>
      <p>{body_words}</p>
    </body></html>"""
    sloppy_audit = audit_ui_slop(sloppy_html, max_words=320)
    counts = dict(sloppy_audit["counts"])
    assert float(sloppy_audit["ui_slop_penalty"]) >= 0.60
    assert int(counts["eyebrow_count"]) >= 1
    assert int(counts["chip_count"]) >= 2
    assert int(counts["pulse_dot_count"]) >= 1
    assert int(counts["indigo_purple_hits"]) >= 2
    assert int(counts["word_count"]) > 320
    assert len(list(sloppy_audit["repairs"])) >= 4

    clean_html = """<!DOCTYPE html>
    <html><head><style>
      body { background: #ffffff; color: #111114; font-family: Inter, sans-serif; }
      section { border-top: 1px solid #e4e4e7; padding: 24px 0; }
    </style></head><body>
      <main>
        <h1>Issue tracking for engineering teams.</h1>
        <p>Planar keeps sprint queues fast with keyboard triage and clear cycle logs.</p>
      </main>
    </body></html>"""
    clean_audit = audit_ui_slop(clean_html, max_words=320)
    assert float(clean_audit["ui_slop_penalty"]) == 0.0
    assert list(clean_audit["repairs"]) == []


def test_audit_ui_slop_allow_reference_effects() -> None:
    ref_style_html = """<!DOCTYPE html>
    <html><head><style>
      .hero { background: linear-gradient(120deg, #6366f1, #0d1738); }
      .card { box-shadow: 0 1px 2px black; box-shadow: 0 2px 4px black; box-shadow: 0 4px 8px black; box-shadow: 0 8px 16px black; }
    </style></head><body>
      <main>
        <h1>Developer payments infrastructure.</h1>
        <p>Meridian Pay handles cards, billing, and payouts with clear API logs.</p>
      </main>
    </body></html>"""
    strict_result = audit_ui_slop(ref_style_html, max_words=240)
    assert float(strict_result["ui_slop_penalty"]) > 0.30

    allowed_result = audit_ui_slop(ref_style_html, max_words=240, allow_reference_effects=True)
    assert float(allowed_result["ui_slop_penalty"]) == 0.0
    assert list(allowed_result["repairs"]) == []
    assert int(dict(allowed_result["counts"])["indigo_purple_hits"]) >= 1
    assert int(dict(allowed_result["counts"])["has_gradient"]) == 1

    eyebrow_plus_ref = ref_style_html.replace(
        "<h1>",
        '<span class="eyebrow">BETA</span><h1>Seamlessly elevate ',
    )
    flagged_result = audit_ui_slop(eyebrow_plus_ref, max_words=240, allow_reference_effects=True)
    assert float(flagged_result["ui_slop_penalty"]) > 0.15
    assert int(dict(flagged_result["counts"])["eyebrow_count"]) >= 1


def test_export_brief_includes_anti_slop_copy_and_eyebrow_rules(tmp_path: Path) -> None:
    store = TasteStore(db_path=tmp_path / "state.db")
    brief = store.export_brief("ws_anti_slop", context="dark_product", dials={"anti_slop_eta": 0.8})
    joined_rules = " ".join(str(rule) for rule in list(brief["anti_slop_rules"])).lower()
    assert "eyebrow" in joined_rules
    assert "pulsing dots" in joined_rules
    assert "buzzwords" in joined_rules
