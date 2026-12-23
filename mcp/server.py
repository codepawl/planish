"""Runnable entry point for the planish stdio MCP server (`python mcp/server.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from planish.mcp.server import serve_stdio

if __name__ == "__main__":
    serve_stdio()
