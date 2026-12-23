# MCP Server Setup (`planish mcp`)

`planish` exposes its 4 taste calibration and evaluation tools over standard-library JSON-RPC 2.0 stdio MCP. There is no separate `planish-mcp` package; run it straight from this repo.

## Start Command

From a local clone:

```bash
PYTHONPATH=src uv run --no-project --with numpy --with pillow python mcp/server.py
```

If installed via `pip install -e .`:

```bash
planish mcp
```

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PLANISH_HOME` | repo root | Overrides where `fixtures/calibration/catalog.json` is loaded from. |
| `PLANISH_STATE_DIR` | `~/.planish` | Directory storing SQLite `state.db` (`taste_profiles`, `taste_choices`, `pending_pairs`). |
| `LOUPE_BIN` | PATH lookup `loupe` | Optional path to `@codepawlhq/loupe` CLI or `bin/loupe.mjs` for `taste_score_render`. |
| `PLANISH_HF_REPO` | `codepawl/planish` | Overrides Hugging Face model repository ID for trained checkpoint lookup. |

## Exposed Tools

1. `taste_next_pair`
2. `taste_record_choice`
3. `taste_export_brief`
4. `taste_score_render`

See [`docs/mcp-contract.md`](../docs/mcp-contract.md) for complete JSON schemas and sample payloads, and [`docs/batten-integration.md`](../docs/batten-integration.md) for plugging `planish` into `batten`.
