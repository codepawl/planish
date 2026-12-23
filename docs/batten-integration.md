# Integrating `planish` into `batten`

`batten` manages multi-provider agent threads, SQLite DAG storage, workspace isolation, and SolidJS UI rendering. `planish` stays a separate Python process communicating over `batten`'s M3 `McpHub` using stdio JSON-RPC 2.0. Zero PyTorch or vision weights load inside the Bun/Rust `batten` daemon.

## Architecture Split

- **`batten`**: hosts thread lifecycle, `templates/agents/*.toml`, lazy MCP spawning + idle hibernation, and the SolidJS A/B taste picker UI.
- **`loupe`**: deterministic Chromium verifier (`@codepawlhq/loupe` / `loupe mcp`) providing `V_det` craft checks and rendered previews.
- **`planish`**: runs `planish mcp` (from this repo), persists workspace taste profiles in SQLite (`~/.planish/state.db` or `PLANISH_STATE_DIR`), selects active A/B pairs, exports OKLCH token briefs, and scores rendered UI outputs.

## Planned Agent Role Template (`templates/agents/frontend-taste.toml`)

```toml
id = "frontend-taste"
label = "Frontend Taste"
description = "Calibrates user visual taste in 6 quick A/B picks, injects OKLCH tokens + anti-slop rules, and scores rendered UIs via loupe."

[mcp.planish]
transport = "stdio"
command = ["uv", "run", "--no-project", "--with", "numpy", "--with", "pillow", "python", "/path/to/planish/mcp/server.py"]
env = { PLANISH_HOME = "/path/to/planish", LOUPE_BIN = "/path/to/loupe/bin/loupe.mjs" }
lazy = true
idle_timeout_ms = 600000

[mcp.loupe]
transport = "stdio"
command = ["node", "/path/to/loupe/bin/loupe-mcp.mjs"]
lazy = true
idle_timeout_ms = 600000

[ui]
panel = "taste-picker"
recommended_calibration_steps = 6
```

*(If `planish` is installed globally via `pip install -e .`, replace `command` with `["planish", "mcp"]`.)*

## Runtime Flow in `batten` (SolidJS + `McpHub`)

1. **Quick Calibration (~20s, first time per workspace/context)**:
   - UI calls `taste_next_pair(workspace_id, context)`.
   - Renders `option_a.html_path` and `option_b.html_path` side-by-side inside sandboxed preview iframes (or pre-captured screenshots).
   - User clicks left, right, or tie -> UI calls `taste_record_choice(workspace_id, pair_id, winner, note)`.
   - Stops once `converged === true` (or step reaches `6`), with an optional skip button.
2. **Brief Injection before Coding**:
   - `batten` calls `taste_export_brief(workspace_id, context, dials)` and appends `prompt_brief` + `anti_slop_rules` + `tokens` to the active coding agent turn.
3. **Closed-Loop Render Audit**:
   - After the coding agent writes frontend code, `batten` calls `taste_score_render(workspace_id, context, preview_url_or_html)`.
   - Passes `critique.craft_repairs`, `critique.taste_shifts`, and `critique.slop_repulsions` back to the agent for up to 2 bounded refinement passes.
   - Whenever the user chooses between two generated UI variants in chat, call `taste_record_choice` silently so taste improves over time.

## Upgrading to Trained Checkpoints Later

No `batten` protocol changes are needed when Phase 1/2 ships trained `planish` heads on Hugging Face (`codepawl/planish`). Install `planish[ml]` in the `planish` environment and `planish.hub.resolve_checkpoint()` loads the updated model behind the exact same 4 MCP tools.
