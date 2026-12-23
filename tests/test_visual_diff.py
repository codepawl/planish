"""Unit tests for visual-diff packet builder, CLI subcommands, and proof persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path

from planish import cli
from planish.calibration import TasteStore, _resolve_loupe_command
from planish.visual_diff import build_visual_diff_packet, extract_loupe_finding_details

CLEAN_HTML = """<!DOCTYPE html>
<html><head><style>body { background: #fff; color: #111; }</style></head>
<body><h1>Simple interface</h1><p>Short readable copy with clear spacing.</p></body></html>"""

SLOPPY_HTML = """<!DOCTYPE html>
<html><head><style>.pill { border-radius: 999px; }</style></head>
<body><span class="eyebrow">01 // LAUNCH</span><h1>Elevate seamlessly</h1>
<span class="pill">New</span><span class="badge">Beta</span></body></html>"""


def test_extract_loupe_finding_details_deduplicates_nested_results() -> None:
    payload = {
        "results": [
            {
                "findings": [
                    {
                        "kind": "cramped-spacing",
                        "severity": "medium",
                        "selector": "section.hero",
                        "message": "Padding is tight",
                        "fix": "Increase padding.",
                    },
                    {
                        "kind": "cramped-spacing",
                        "severity": "medium",
                        "selector": "section.hero",
                        "message": "Padding is tight",
                        "fix": "Increase padding.",
                    },
                ]
            }
        ]
    }
    details = extract_loupe_finding_details(payload)
    assert len(details) == 1
    assert details[0]["kind"] == "cramped-spacing"
    assert details[0]["selector"] == "section.hero"


def test_build_visual_diff_packet_routes_next_action() -> None:
    craft_packet = build_visual_diff_packet(
        html_text=CLEAN_HTML,
        draft_png_path="draft.png",
        reference_png_path="ref.png",
        loupe_payload={
            "findings": [
                {"kind": "overlap", "severity": "high", "selector": "h1", "message": "Overlaps nav"}
            ]
        },
    )
    assert craft_packet["next_action"] == "craft_repair"
    assert "Overlaps nav" in str(craft_packet["vlm_prompt"])

    slop_packet = build_visual_diff_packet(html_text=SLOPPY_HTML, draft_png_path="draft.png")
    assert slop_packet["next_action"] == "anti_slop_repair"

    diff_packet = build_visual_diff_packet(
        html_text=CLEAN_HTML,
        draft_png_path="draft.png",
        reference_png_path="ref.png",
    )
    assert diff_packet["next_action"] == "visual_diff_refine"
    assert "Image 1" in str(diff_packet["vlm_prompt"])

    done_packet = build_visual_diff_packet(html_text=CLEAN_HTML)
    assert done_packet["next_action"] == "done"


def test_cli_audit_slop_text_and_ui(tmp_path: Path, capsys) -> None:
    exit_code_text = cli.main(["audit-slop", "Seamlessly elevate your workflow today.", "--mode", "text"])
    assert exit_code_text == 0
    text_out = json.loads(capsys.readouterr().out)
    assert float(text_out["text_slop_score"]) > 0.0

    html_file = tmp_path / "sample.html"
    html_file.write_text(CLEAN_HTML, encoding="utf-8")
    exit_code_ui = cli.main(["audit-slop", str(html_file), "--mode", "ui"])
    assert exit_code_ui == 0
    ui_out = json.loads(capsys.readouterr().out)
    assert float(ui_out["ui_slop_penalty"]) == 0.0


def test_score_render_persists_proof_and_visual_diff_offline(tmp_path: Path, monkeypatch) -> None:
    if _resolve_loupe_command() is None:
        return
    monkeypatch.setenv("PLANISH_DISABLE_NEURAL", "1")
    fixture_html = Path(__file__).resolve().parents[1] / "fixtures" / "calibration" / "01_swiss_editorial.html"
    ref_png = tmp_path / "ref.png"
    ref_png.write_bytes(b"placeholder")
    proof_dir = tmp_path / "proof"

    store = TasteStore(db_path=tmp_path / "state.db")
    result = store.score_render(
        "ws_visual_diff",
        str(fixture_html),
        context="editorial",
        reference_png=str(ref_png),
        save_proof_dir=str(proof_dir),
        max_words=380,
    )
    assert result["loupe_available"] is True
    assert Path(result["artifacts"]["draft_png"]).is_file()
    assert result["visual_diff"]["next_action"] in ("craft_repair", "anti_slop_repair", "visual_diff_refine", "done")
    assert Path(os.path.join(proof_dir, "desktop-light.png")).is_file()
