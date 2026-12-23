"""Pure-stdlib JSON-RPC 2.0 stdio MCP server exposing the 4 planish taste tools."""

from __future__ import annotations

import json
import sys
from typing import Any

from planish import __version__
from planish.calibration import TasteStore

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "taste_next_pair",
        "description": "Select the next craft-matched A/B UI pair maximizing uncertainty over the workspace taste vector.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "description": "Workspace or project identifier."},
                "context": {"type": "string", "default": "general", "description": "Product or visual context."},
            },
            "required": ["workspace_id"],
        },
    },
    {
        "name": "taste_record_choice",
        "description": "Record a user's A/B choice ('a', 'b', or 'tie') and update the workspace taste vector.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string"},
                "context": {"type": "string", "default": "general"},
                "pair_id": {"type": "string"},
                "winner": {"type": "string", "enum": ["a", "b", "tie"]},
                "note": {"type": "string", "default": ""},
            },
            "required": ["workspace_id", "pair_id", "winner"],
        },
    },
    {
        "name": "taste_export_brief",
        "description": "Export concrete OKLCH tokens, low-saturation exemplars, and anti-slop constraints from the workspace taste profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string"},
                "context": {"type": "string", "default": "general"},
                "dials": {
                    "type": "object",
                    "properties": {
                        "density": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                        "warmth": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                        "expressiveness": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                        "maya_kappa": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "anti_slop_eta": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                },
            },
            "required": ["workspace_id"],
        },
    },
    {
        "name": "taste_score_render",
        "description": "Score a rendered HTML file or URL via loupe and return monotonic craft score, 3-channel critique, anti-slop audit, and optional visual-diff packet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string"},
                "context": {"type": "string", "default": "general"},
                "html_or_url": {"type": "string"},
                "reference_png": {"type": "string", "description": "Optional target reference PNG path for visual-diff critique."},
                "save_proof_dir": {"type": "string", "description": "Optional directory to persist rendered desktop-light.png."},
                "max_words": {"type": "integer", "minimum": 40, "maximum": 4000, "default": 380},
            },
            "required": ["workspace_id", "html_or_url"],
        },
    },
]


def _dispatch_tool(store: TasteStore, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "taste_next_pair":
        return store.next_pair(
            workspace_id=str(arguments["workspace_id"]),
            context=str(arguments.get("context", "general")),
        )
    if tool_name == "taste_record_choice":
        return store.record_choice(
            workspace_id=str(arguments["workspace_id"]),
            pair_id=str(arguments["pair_id"]),
            winner=str(arguments["winner"]),
            context=str(arguments.get("context", "general")),
            note=str(arguments.get("note", "")),
        )
    if tool_name == "taste_export_brief":
        return store.export_brief(
            workspace_id=str(arguments["workspace_id"]),
            context=str(arguments.get("context", "general")),
            dials=arguments.get("dials"),
        )
    if tool_name == "taste_score_render":
        return store.score_render(
            workspace_id=str(arguments["workspace_id"]),
            html_or_url=str(arguments["html_or_url"]),
            context=str(arguments.get("context", "general")),
            reference_png=str(arguments["reference_png"]) if arguments.get("reference_png") else None,
            save_proof_dir=str(arguments["save_proof_dir"]) if arguments.get("save_proof_dir") else None,
            max_words=int(arguments.get("max_words", 380)),
        )
    raise ValueError(f"Unknown tool: {tool_name}")


def handle_request(message: dict[str, Any], store: TasteStore) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}

    if method == "notifications/initialized" or request_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "planish", "version": __version__},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": TOOLS},
        }

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = params.get("arguments") or {}
        try:
            payload = _dispatch_tool(store, tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                },
            }
        except Exception as error:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(error)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(store: TasteStore | None = None) -> None:
    """Serve newline-delimited JSON-RPC 2.0 MCP requests over stdin/stdout."""
    active_store = store or TasteStore()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            error_response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
            sys.stdout.write(json.dumps(error_response) + "\n")
            sys.stdout.flush()
            continue

        response = handle_request(message, active_store)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
