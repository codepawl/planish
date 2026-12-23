# `planish` MCP Contract (v1)

Transport: newline-delimited JSON-RPC 2.0 over stdio (`protocolVersion: "2024-11-05"`).
Server info: `{ "name": "planish", "version": "0.1.0" }`.

All tool responses return MCP `content: [{ "type": "text", "text": "<json string>" }]` with `isError: false` on success and `isError: true` on validation or runtime failure.

---

## 1. `taste_next_pair`

Select the next unseen craft-matched A/B UI pair maximizing posterior uncertainty over the workspace taste vector `z_{u,c}`. Early turns bias toward orthogonal axes before refining top ambiguities.

**Input Schema**

```json
{
  "type": "object",
  "properties": {
    "workspace_id": { "type": "string" },
    "context": { "type": "string", "default": "general" }
  },
  "required": ["workspace_id"]
}
```

**Sample Response**

```json
{
  "workspace_id": "demo-app",
  "context": "landing-page",
  "pair_id": "swiss_editorial__vs__monochrome_brutalist",
  "step": 1,
  "recommended_steps": 6,
  "axis_probe": "warmth",
  "confidence": 0.0,
  "option_a": {
    "id": "swiss_editorial",
    "label": "Swiss Editorial",
    "description": "Warm off-white canvas, calm serif headline, asymmetric numbered reading list.",
    "html_path": "/path/to/planish/fixtures/calibration/01_swiss_editorial.html",
    "style_vector": {
      "density": -0.55,
      "warmth": 0.45,
      "expressiveness": 0.15,
      "contrast_mood": 0.65,
      "typographic_voice": 0.85,
      "novelty": 0.1
    },
    "tokens": {
      "bg": "oklch(0.985 0.008 95)",
      "fg": "oklch(0.19 0.006 90)",
      "surface": "oklch(0.955 0.012 95)",
      "accent": "oklch(0.24 0.01 90)",
      "font_display": "Georgia, serif",
      "font_body": "system-ui, sans-serif",
      "radius": "2px",
      "spacing": "generous"
    },
    "saturation_prior": 0.14
  },
  "option_b": { "...": "same shape as option_a" }
}
```

---

## 2. `taste_record_choice`

Update the workspace/context taste latent and shrink uncertainty along the contrasted axes.

**Input Schema**

```json
{
  "type": "object",
  "properties": {
    "workspace_id": { "type": "string" },
    "context": { "type": "string", "default": "general" },
    "pair_id": { "type": "string" },
    "winner": { "type": "string", "enum": ["a", "b", "tie"] },
    "note": { "type": "string", "default": "" }
  },
  "required": ["workspace_id", "pair_id", "winner"]
}
```

**Sample Response**

```json
{
  "workspace_id": "demo-app",
  "context": "landing-page",
  "pair_id": "swiss_editorial__vs__monochrome_brutalist",
  "winner": "a",
  "step": 1,
  "recommended_steps": 6,
  "converged": false,
  "confidence": 0.2784,
  "taste_vector": {
    "density": -0.36,
    "warmth": 0.5175,
    "expressiveness": -0.2475,
    "contrast_mood": -0.135,
    "typographic_voice": 0.6525,
    "novelty": -0.2025
  },
  "uncertainty": {
    "density": 0.8588,
    "warmth": 0.7618,
    "expressiveness": 0.9255,
    "contrast_mood": 0.9764,
    "typographic_voice": 0.6797,
    "novelty": 0.949
  }
}
```

---

## 3. `taste_export_brief`

Translate `z_{u,c}` plus optional user dials into concrete OKLCH tokens, top low-saturation exemplars, an anti-slop negative list, and a compact prompt-ready brief.

**Input Schema**

```json
{
  "type": "object",
  "properties": {
    "workspace_id": { "type": "string" },
    "context": { "type": "string", "default": "general" },
    "dials": {
      "type": "object",
      "properties": {
        "density": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
        "warmth": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
        "expressiveness": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
        "maya_kappa": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "anti_slop_eta": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
      }
    }
  },
  "required": ["workspace_id"]
}
```

**Sample Response**

```json
{
  "workspace_id": "demo-app",
  "context": "landing-page",
  "step": 6,
  "confidence": 0.74,
  "taste_vector": { "...": "6 floats in [-1, 1]" },
  "dials": { "maya_kappa": 0.45, "anti_slop_eta": 0.8 },
  "tokens": {
    "bg": "oklch(0.985 0.008 95)",
    "fg": "oklch(0.19 0.006 90)",
    "surface": "oklch(0.955 0.012 95)",
    "accent": "oklch(0.24 0.01 90)",
    "font_display": "Georgia, serif",
    "font_body": "system-ui, sans-serif",
    "radius": "2px",
    "spacing": "generous"
  },
  "exemplars": ["option_a_top1", "option_a_top2"],
  "anti_slop_rules": ["..."],
  "prompt_brief": "Design context: landing-page. Reference direction: ..."
}
```

---

## 4. `taste_score_render`

Invoke `loupe` (resolved via `LOUPE_BIN` or PATH) on a local HTML file or HTTP(S) URL, compute `V_det` separating hard `findings` from advisory `warnings`, evaluate the monotonic lexicographic score, and return 3 structured critique channels.

**Input Schema**

```json
{
  "type": "object",
  "properties": {
    "workspace_id": { "type": "string" },
    "context": { "type": "string", "default": "general" },
    "html_or_url": { "type": "string" }
  },
  "required": ["workspace_id", "html_or_url"]
}
```

**Sample Response**

```json
{
  "workspace_id": "demo-app",
  "context": "landing-page",
  "target": "dist/index.html",
  "loupe_available": true,
  "scores": {
    "total_monotonic": 1.621,
    "v_det_craft": 1.0,
    "u_taste_proxy": 0.5,
    "u_maya_anti_slop": 0.8,
    "slop_density_prior": 0.25
  },
  "craft": {
    "v_det": 1.0,
    "n_findings": 0,
    "n_warnings": 0,
    "hard_fail": false,
    "passed": true,
    "finding_counts": {},
    "warning_counts": {}
  },
  "critique": {
    "craft_repairs": [],
    "taste_shifts": ["Align surface tokens toward `Swiss Editorial` (...)"],
    "slop_repulsions": []
  }
}
```

If `loupe` is not installed or `LOUPE_BIN` is unset, `taste_score_render` returns `loupe_available: false` with a clear `error` field instead of crashing the MCP server.
