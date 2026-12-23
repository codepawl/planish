"""End-to-end JSON-RPC 2.0 stdio MCP server tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = REPO_ROOT / "mcp" / "server.py"


def _call_mcp_sequence(requests: list[dict[str, object]], state_dir: Path) -> list[dict[str, object]]:
    env = dict(os.environ)
    env["PLANISH_STATE_DIR"] = str(state_dir)
    env["PLANISH_HOME"] = str(REPO_ROOT)
    input_lines = "\n".join(json.dumps(item) for item in requests) + "\n"
    completed = subprocess.run(
        [sys.executable, str(SERVER_SCRIPT)],
        input=input_lines,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]


def test_mcp_stdio_roundtrip(tmp_path: Path) -> None:
    init_responses = _call_mcp_sequence(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "taste_next_pair", "arguments": {"workspace_id": "mcp-test", "context": "docs"}},
            },
        ],
        tmp_path,
    )
    assert len(init_responses) == 3
    assert init_responses[0]["result"]["serverInfo"]["name"] == "planish"
    tool_names = [tool["name"] for tool in init_responses[1]["result"]["tools"]]
    assert tool_names == [
        "taste_next_pair",
        "taste_record_choice",
        "taste_export_brief",
        "taste_score_render",
    ]

    pair_payload = json.loads(init_responses[2]["result"]["content"][0]["text"])
    pair_id = pair_payload["pair_id"]

    followup_responses = _call_mcp_sequence(
        [
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "taste_record_choice",
                    "arguments": {
                        "workspace_id": "mcp-test",
                        "context": "docs",
                        "pair_id": pair_id,
                        "winner": "b",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "taste_export_brief",
                    "arguments": {"workspace_id": "mcp-test", "context": "docs"},
                },
            },
        ],
        tmp_path,
    )
    recorded = json.loads(followup_responses[0]["result"]["content"][0]["text"])
    assert recorded["step"] == 1
    assert recorded["winner"] == "b"
    brief = json.loads(followup_responses[1]["result"]["content"][0]["text"])
    assert brief["step"] == 1
    assert "tokens" in brief
