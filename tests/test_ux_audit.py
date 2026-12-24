"""Tests for UX nonsense auditing, live Playwright ASG probing, and dual-gate repair rollback."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from planish.cli import main as cli_main
from planish.repair_gate import evaluate_repair_round
from planish.ux_audit import audit_ux, audit_ux_static
from planish.visual_diff import build_visual_diff_packet


def test_audit_ux_static_catches_nonsense_and_count_mismatch() -> None:
    broken_html = """<!DOCTYPE html><html><head><style>
    .a { position: absolute; top: 0; }
    .b { position: absolute; top: 20px; }
    .c { position: relative; }
    </style></head><body>
    <h1>Orders</h1>
    <p>Lorem ipsum dolor sit amet. Showing 5 items below.</p>
    <ul><li>Order 1</li><li>Order 2</li></ul>
    <button onclick="alert('saved')">Save</button>
    <button></button>
    <a href="#">Open</a>
    </body></html>"""
    report = audit_ux_static(broken_html)
    assert len(list(report["placeholder_hits"])) >= 1
    assert len(list(report["count_mismatches"])) == 1
    assert report["count_mismatches"][0]["claimed"] == 5
    assert report["count_mismatches"][0]["actual"] == 2
    assert len(list(report["fake_alert_handlers"])) == 1
    assert len(list(report["missing_accessible_labels"])) == 1
    assert len(list(report["dead_links"])) == 1
    assert float(report["position_absolute_ratio"]) > 0.5


def test_repair_gate_accept_rollback_and_exploit_defense() -> None:
    baseline = {
        "v_det": 0.90,
        "n_findings": 2,
        "ux_hard_failures": 1,
        "ux_score": 0.78,
        "slop_prob": 0.50,
        "u_maya": 0.45,
        "position_absolute_ratio": 0.05,
    }
    good = {**baseline, "v_det": 1.0, "n_findings": 0, "ux_hard_failures": 0, "ux_score": 1.0, "slop_prob": 0.15}
    accepted = evaluate_repair_round(baseline, good, round_index=1, max_rounds=3, attempted_target="craft:contrast:h1")
    assert accepted["accepted"] is True
    assert accepted["decision"] == "accept"
    assert accepted["should_stop"] is True
    assert accepted["stop_reason"] == "all_gates_clean"
    assert "craft:contrast:h1" in accepted["avoid_targets"]

    craft_reg = {**baseline, "v_det": 0.70, "n_findings": 4, "ux_hard_failures": 0}
    rolled_back = evaluate_repair_round(baseline, craft_reg, round_index=1, max_rounds=3)
    assert rolled_back["accepted"] is False
    assert rolled_back["decision"] == "rollback"
    assert any("regression" in reason for reason in rolled_back["regressions"])

    abs_exploit = {**baseline, "v_det": 1.0, "n_findings": 0, "position_absolute_ratio": 0.35}
    blocked = evaluate_repair_round(baseline, abs_exploit, round_index=1, max_rounds=3)
    assert blocked["accepted"] is False
    assert any("position_absolute_exploit" in reason for reason in blocked["regressions"])

    maxed = evaluate_repair_round(baseline, good, round_index=3, max_rounds=3)
    assert maxed["should_stop"] is True
    assert maxed["stop_reason"] == "max_rounds_reached"


def test_visual_diff_routes_ux_repair_and_judge_hygiene() -> None:
    packet = build_visual_diff_packet(
        html_text="<html><body><h1>Clean</h1></body></html>",
        ux_audit={"hard_failures": ["dead_control: 'Export CSV' (no_state_or_network_mutation)"]},
    )
    assert packet["next_action"] == "ux_repair"
    assert packet["selected_target"]["channel"] == "ux_repair"
    assert "Never draw bounding boxes" in str(packet["vlm_prompt"])


def test_live_playwright_asg_audit_broken_vs_clean(tmp_path: Path, capsys) -> None:
    loupe_bin = os.environ.get("LOUPE_BIN", "").strip()
    if not loupe_bin or not Path(loupe_bin).exists():
        pytest.skip("Set LOUPE_BIN to run live Chrome Playwright UX ASG test.")

    broken_html = tmp_path / "broken_nonsense_app.html"
    broken_html.write_text(
        """<!DOCTYPE html><html><head><style>
        .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.4); }
        </style></head><body>
        <h1>Broken Dashboard</h1>
        <p>Lorem ipsum dolor sit amet. Showing 5 items below.</p>
        <ul><li>Row A</li><li>Row B</li></ul>
        <button id="export-btn">Export CSV</button>
        <button role="tab" id="tab-analytics">Analytics</button>
        <button id="save-btn" onclick="alert('saved')">Save</button>
        <button id="crash-btn">Crash</button>
        <div id="orphan-modal" class="modal" role="dialog"><p>Unreachable</p></div>
        <script>
        document.getElementById('crash-btn').addEventListener('click', () => {
            const emptyObj = null;
            emptyObj.boom();
        });
        </script>
        </body></html>""",
        encoding="utf-8",
    )

    clean_html = tmp_path / "clean_working_app.html"
    clean_html.write_text(
        """<!DOCTYPE html><html><head><style>
        body { font-family: sans-serif; padding: 24px; }
        .hidden { display: none; }
        </style></head><body>
        <h1>Clean Tasks</h1>
        <p id="count-label">Showing 2 items</p>
        <ul id="task-list"><li>Draft spec</li><li>Verify build</li></ul>
        <div role="tablist">
          <button role="tab" id="tab-open" aria-selected="true">Open</button>
          <button role="tab" id="tab-done" aria-selected="false">Done</button>
        </div>
        <button id="filter-btn" type="button">Filter active</button>
        <button id="open-modal-btn" type="button">Details</button>
        <dialog id="details-dialog"><p>Task metadata</p><button id="close-modal-btn" type="button">Close</button></dialog>
        <script>
        const tabOpen = document.getElementById('tab-open');
        const tabDone = document.getElementById('tab-done');
        const countLabel = document.getElementById('count-label');
        const list = document.getElementById('task-list');
        tabDone.addEventListener('click', () => {
            tabOpen.setAttribute('aria-selected', 'false');
            tabDone.setAttribute('aria-selected', 'true');
            list.innerHTML = '<li>Setup repo</li>';
            countLabel.textContent = 'Showing 1 items';
        });
        tabOpen.addEventListener('click', () => {
            tabOpen.setAttribute('aria-selected', 'true');
            tabDone.setAttribute('aria-selected', 'false');
            list.innerHTML = '<li>Draft spec</li><li>Verify build</li>';
            countLabel.textContent = 'Showing 2 items';
        });
        document.getElementById('filter-btn').addEventListener('click', () => {
            list.innerHTML = '<li>Draft spec</li>';
            countLabel.textContent = 'Showing 1 items';
        });
        const dialog = document.getElementById('details-dialog');
        document.getElementById('open-modal-btn').addEventListener('click', () => dialog.showModal());
        document.getElementById('close-modal-btn').addEventListener('click', () => dialog.close());
        </script>
        </body></html>""",
        encoding="utf-8",
    )

    exit_code = cli_main(["audit-ux", str(broken_html)])
    assert exit_code == 0
    broken_report = json.loads(capsys.readouterr().out)
    assert broken_report["ux_passed"] is False
    assert broken_report["live_asg_probe"]["ok"] is True
    assert len(broken_report["live_asg_probe"]["dead_controls"]) >= 2
    assert len(broken_report["live_asg_probe"]["fake_dialog_stubs"]) >= 1
    assert len(broken_report["live_asg_probe"]["runtime_errors"]) >= 1
    assert len(broken_report["live_asg_probe"]["orphan_modals"]) >= 1
    assert any("placeholder:" in item for item in broken_report["hard_failures"])
    assert any("count_mismatch:" in item for item in broken_report["hard_failures"])

    clean_report = audit_ux(str(clean_html), run_live=True, loupe_bin=loupe_bin)
    assert clean_report["live_asg_probe"]["ok"] is True
    assert clean_report["live_asg_probe"]["dead_controls"] == []
    assert clean_report["ux_passed"] is True
    assert clean_report["hard_failures"] == []
    assert float(clean_report["ux_score"]) >= 0.90
