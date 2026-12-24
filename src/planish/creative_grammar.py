"""MSR-inspired creative design grammar, multi-reference blending, and typed RubSE rubrics."""

from __future__ import annotations

import hashlib
import numpy as np

RUBSE_ASPECTS = (
    "layout_geometry",
    "spacing_density",
    "typography_text",
    "styling_visual",
    "completeness",
)

DESIGN_ATTRIBUTES: dict[str, list[dict[str, object]]] = {
    "layout_topology": [
        {
            "id": "asymmetric_split_60_40",
            "label": "Asymmetric 60/40 Split",
            "guidance": "Lead with an off-center 60/40 horizontal split pairing headline copy with a concrete product artifact.",
            "incompatible_with": ("bento_metric_mosaic",),
            "taste_bias": {"expressiveness": 0.4, "novelty": 0.4},
            "slop_risk": 0.10,
        },
        {
            "id": "editorial_broadsheet_grid",
            "label": "Editorial Broadsheet Columns",
            "guidance": "Use crisp vertical column rules and numbered reading rows instead of floating rounded boxes.",
            "incompatible_with": ("bento_metric_mosaic", "floating_canvas_stack"),
            "taste_bias": {"density": 0.3, "warmth": 0.2, "typographic_voice": 0.5},
            "slop_risk": 0.05,
        },
        {
            "id": "single_column_atelier",
            "label": "Single-Column Atelier Flow",
            "guidance": "Anchor the page along one disciplined vertical axis with alternating full-width visual plates.",
            "incompatible_with": ("sidebar_rail_nav",),
            "taste_bias": {"density": -0.5, "warmth": 0.3},
            "slop_risk": 0.08,
        },
        {
            "id": "bento_metric_mosaic",
            "label": "Structured Metric Mosaic",
            "guidance": "Compose 2 to 4 uneven grid spans directly reflecting data hierarchy, never uniform 3-card rows.",
            "incompatible_with": ("editorial_broadsheet_grid", "asymmetric_split_60_40"),
            "taste_bias": {"density": 0.6, "expressiveness": 0.2},
            "slop_risk": 0.30,
        },
        {
            "id": "floating_canvas_stack",
            "label": "Layered Index Stack",
            "guidance": "Use overlapping typographic index rows and crisp hairline dividers to convey depth without heavy blur.",
            "incompatible_with": ("editorial_broadsheet_grid",),
            "taste_bias": {"expressiveness": 0.6, "novelty": 0.6},
            "slop_risk": 0.18,
        },
    ],
    "navigation_pattern": [
        {
            "id": "minimal_top_bar",
            "label": "Minimal Single-Row Top Bar",
            "guidance": "Keep navigation to a concise brand mark and at most 4 direct text links with one primary action.",
            "incompatible_with": (),
            "taste_bias": {"density": -0.3},
            "slop_risk": 0.12,
        },
        {
            "id": "sidebar_rail_nav",
            "label": "Persistent Left Index Rail",
            "guidance": "Place section jumps and key controls in a slim left rail leaving the main canvas uninterrupted.",
            "incompatible_with": ("full_bleed_poster_hero", "single_column_atelier"),
            "taste_bias": {"density": 0.5, "novelty": 0.3},
            "slop_risk": 0.06,
        },
        {
            "id": "inline_section_toc",
            "label": "Inline Sticky Section TOC",
            "guidance": "Embed a quiet table-of-contents bar anchored right below the title block for rapid scanning.",
            "incompatible_with": (),
            "taste_bias": {"density": 0.2, "typographic_voice": 0.3},
            "slop_risk": 0.07,
        },
        {
            "id": "corner_utility_nav",
            "label": "Sparse Corner Utility Anchors",
            "guidance": "Pin wordmark top-left and compact action anchors top-right over generous open canvas.",
            "incompatible_with": (),
            "taste_bias": {"density": -0.6, "expressiveness": 0.4, "novelty": 0.5},
            "slop_risk": 0.05,
        },
    ],
    "hero_composition": [
        {
            "id": "left_aligned_workbench",
            "label": "Left-Aligned Proof Hero",
            "guidance": "Anchor the title left alongside an interactive or live-rendered product artifact above the fold.",
            "incompatible_with": (),
            "taste_bias": {"density": 0.2, "novelty": 0.2},
            "slop_risk": 0.08,
        },
        {
            "id": "full_bleed_poster_hero",
            "label": "Full-Bleed Typographic Poster",
            "guidance": "Treat the opening viewport as a stark poster with oversized display type and minimal copy.",
            "incompatible_with": ("sidebar_rail_nav",),
            "taste_bias": {"expressiveness": 0.7, "novelty": 0.5, "density": -0.5},
            "slop_risk": 0.10,
        },
        {
            "id": "split_specimen_hero",
            "label": "Split Spec Sheet Hero",
            "guidance": "Pair a tight technical spec column against a clean visual specimen frame separated by a 1px rule.",
            "incompatible_with": (),
            "taste_bias": {"density": 0.3, "warmth": -0.2},
            "slop_risk": 0.05,
        },
        {
            "id": "data_first_dashboard_hero",
            "label": "Live Output First Hero",
            "guidance": "Open straight into the primary table, editor, or output chart with no marketing banner.",
            "incompatible_with": (),
            "taste_bias": {"density": 0.7, "expressiveness": -0.2},
            "slop_risk": 0.07,
        },
    ],
    "typography_pairing": [
        {
            "id": "warm_serif_editorial",
            "label": "Editorial Serif + Clean Sans",
            "guidance": "Pair a high-contrast display serif heading with crisp grotesque body copy and generous line height.",
            "incompatible_with": ("brutalist_mono_type",),
            "taste_bias": {"warmth": 0.6, "typographic_voice": 0.7},
            "slop_risk": 0.06,
        },
        {
            "id": "neo_grotesk_tight",
            "label": "Tight Neo-Grotesk Scale",
            "guidance": "Use one disciplined neo-grotesk family with tight display tracking and stark weight contrast.",
            "incompatible_with": (),
            "taste_bias": {"warmth": -0.2, "density": 0.2},
            "slop_risk": 0.15,
        },
        {
            "id": "brutalist_mono_type",
            "label": "Technical Mono + Tabular Grid",
            "guidance": "Use monospace headings and tabular numerals across specs, metrics, and compact metadata rows.",
            "incompatible_with": ("warm_serif_editorial",),
            "taste_bias": {"warmth": -0.5, "novelty": 0.4, "density": 0.4},
            "slop_risk": 0.07,
        },
        {
            "id": "humanist_sans_duo",
            "label": "Humanist Sans + Mono Details",
            "guidance": "Set narrative copy in an open humanist sans and reserve monospace strictly for numbers and IDs.",
            "incompatible_with": (),
            "taste_bias": {"warmth": 0.3, "density": -0.1},
            "slop_risk": 0.08,
        },
    ],
    "surface_rhythm": [
        {
            "id": "hairline_tonal_planes",
            "label": "Hairline Tonal Planes",
            "guidance": "Separate regions via 1px hairline borders and subtle tonal steps instead of drop shadows.",
            "incompatible_with": (),
            "taste_bias": {"density": 0.1, "novelty": 0.2},
            "slop_risk": 0.04,
        },
        {
            "id": "alternating_band_polarity",
            "label": "Alternating High-Contrast Bands",
            "guidance": "Alternate light and deep dark full-width bands across major sections to pace vertical scrolling.",
            "incompatible_with": (),
            "taste_bias": {"expressiveness": 0.5, "novelty": 0.3},
            "slop_risk": 0.10,
        },
        {
            "id": "paper_grain_warm_matte",
            "label": "Warm Matte Paper Layers",
            "guidance": "Use matte neutral paper surfaces with crisp ink hierarchy and zero frosted-glass blur.",
            "incompatible_with": (),
            "taste_bias": {"warmth": 0.6, "expressiveness": 0.1},
            "slop_risk": 0.05,
        },
        {
            "id": "stark_wireframe_flat",
            "label": "Stark Flat Structural Frame",
            "guidance": "Keep zero border-radius or subtle 2px corners with high-contrast monochrome rules and one accent.",
            "incompatible_with": (),
            "taste_bias": {"warmth": -0.5, "expressiveness": 0.3, "novelty": 0.4},
            "slop_risk": 0.04,
        },
    ],
}

AXIS_ORDER = tuple(DESIGN_ATTRIBUTES.keys())


def _is_compatible(candidate: dict[str, object], chosen_ids: set[str]) -> bool:
    blocked = set(str(item) for item in candidate.get("incompatible_with", ()))
    if blocked & chosen_ids:
        return False
    candidate_id = str(candidate["id"])
    for options in DESIGN_ATTRIBUTES.values():
        for option in options:
            if str(option["id"]) in chosen_ids and candidate_id in set(
                str(item) for item in option.get("incompatible_with", ())
            ):
                return False
    return True


def _compute_signature(chosen_map: dict[str, dict[str, object]]) -> str:
    joined = "|".join(f"{axis}={chosen_map[axis]['id']}" for axis in AXIS_ORDER if axis in chosen_map)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]


def sample_design_attributes(
    seed: int = 0,
    *,
    avoid_signatures: list[str] | None = None,
    taste_vector: dict[str, float] | None = None,
    anti_slop_eta: float = 0.8,
) -> dict[str, object]:
    """Sample one conflict-free attribute per axis using ancestral-style compatibility filtering."""
    avoided = set(avoid_signatures or [])
    taste = dict(taste_vector or {})
    rng = np.random.default_rng(max(0, int(seed)))

    chosen_final: dict[str, dict[str, object]] = {}
    signature_final = ""
    for attempt in range(24):
        chosen: dict[str, dict[str, object]] = {}
        chosen_ids: set[str] = set()
        for axis in AXIS_ORDER:
            candidates = [
                option for option in DESIGN_ATTRIBUTES[axis] if _is_compatible(option, chosen_ids)
            ]
            if not candidates:
                candidates = list(DESIGN_ATTRIBUTES[axis])
            logits = []
            for option in candidates:
                bias_map = option.get("taste_bias", {})
                affinity = 0.0
                if isinstance(bias_map, dict):
                    for taste_axis, weight in bias_map.items():
                        affinity += float(taste.get(str(taste_axis), 0.0)) * float(weight)
                slop_penalty = float(anti_slop_eta) * 2.2 * float(option.get("slop_risk", 0.1))
                logits.append(0.9 * affinity - slop_penalty)
            logit_array = np.array(logits, dtype=np.float64)
            # Moderate temperature preserves creative diversity while leaning toward taste.
            temperature = 0.85 if attempt == 0 else 1.15
            shifted = (logit_array - np.max(logit_array)) / temperature
            probs = np.exp(shifted)
            probs = probs / np.sum(probs)
            picked_index = int(rng.choice(len(candidates), p=probs))
            picked = candidates[picked_index]
            chosen[axis] = {
                "id": str(picked["id"]),
                "label": str(picked["label"]),
                "guidance": str(picked["guidance"]),
            }
            chosen_ids.add(str(picked["id"]))
        sig = _compute_signature(chosen)
        chosen_final = chosen
        signature_final = sig
        if sig not in avoided:
            break

    return {
        "signature": signature_final,
        "attributes": chosen_final,
        "constraints_satisfied": True,
        "avoided_count": len(avoided),
    }


def compute_attribute_vendi_score(configs: list[dict[str, object]]) -> float:
    """Compute Vendi Score exp(H(eigenvalues(K/n))) over sampled attribute configurations."""
    if not configs:
        return 0.0
    if len(configs) == 1:
        return 1.0
    vocab: list[str] = []
    for axis in AXIS_ORDER:
        for option in DESIGN_ATTRIBUTES[axis]:
            vocab.append(f"{axis}:{option['id']}")
    vocab_index = {token: index for index, token in enumerate(vocab)}
    matrix = np.zeros((len(configs), len(vocab)), dtype=np.float64)
    for row_index, config in enumerate(configs):
        attrs = config.get("attributes", {})
        if not isinstance(attrs, dict):
            continue
        for axis in AXIS_ORDER:
            entry = attrs.get(axis)
            if isinstance(entry, dict) and "id" in entry:
                key = f"{axis}:{entry['id']}"
                if key in vocab_index:
                    matrix[row_index, vocab_index[key]] = 1.0
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    unit = matrix / norms
    kernel = (unit @ unit.T) / float(len(configs))
    eigenvalues = np.linalg.eigvalsh(kernel)
    positive = eigenvalues[eigenvalues > 1e-12]
    if len(positive) == 0:
        return 1.0
    entropy = -float(np.sum(positive * np.log(positive)))
    return round(float(np.exp(entropy)), 4)


def build_multi_ref_blend(
    top_exemplars: list[dict[str, object]],
    canon_references: list[dict[str, object]],
    system_anchor_tokens: dict[str, object],
    *,
    context: str = "general",
    fallback_pool: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Synthesize >= 3 distinct references across disjoint channels under one immutable System Anchor."""
    deduped: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for source_list in (canon_references, top_exemplars, fallback_pool or []):
        for item in source_list:
            ref_id = str(item.get("id", "")).strip()
            if not ref_id or ref_id in seen_ids:
                continue
            seen_ids.add(ref_id)
            deduped.append(
                {
                    "id": ref_id,
                    "label": str(item.get("label", ref_id)),
                    "source": str(item.get("url", item.get("html_path", ""))),
                }
            )
            if len(deduped) >= 4:
                break
        if len(deduped) >= 4:
            break

    channels = (
        ("layout_mechanics", "Borrow section pacing, column rhythm, and visual hierarchy proportions only."),
        ("typographic_hierarchy", "Borrow heading-to-body scale ratio, weight pairing, and line-length discipline only."),
        ("motion_and_surface", "Borrow border/tonal contrast restraint and hover/transition timing only."),
    )
    assignments: list[dict[str, object]] = []
    for channel_index, (channel_name, rule_text) in enumerate(channels):
        if not deduped:
            break
        chosen = deduped[channel_index % len(deduped)]
        assignments.append(
            {
                "channel": channel_name,
                "reference_id": chosen["id"],
                "reference_label": chosen["label"],
                "borrow_rule": rule_text,
            }
        )

    anchor_copy = {
        key: system_anchor_tokens[key]
        for key in ("bg", "fg", "accent", "font_display", "radius")
        if key in system_anchor_tokens
    }
    return {
        "context": context,
        "system_anchor": anchor_copy,
        "unique_reference_count": len({str(entry["reference_id"]) for entry in assignments}),
        "channel_assignments": assignments,
        "anti_cloning_rules": [
            "Synthesize mechanics from all assigned references inside the same screen instead of copying one site per section.",
            "Translate every borrowed mechanic into the immutable system_anchor palette and radius tokens.",
            "Never copy third-party logos, proprietary copy, photography, or unlicensed fonts.",
        ],
        "glance_test_5s": (
            "Could this exact visual sell an unrelated product in 5 seconds? "
            "If yes, replace generic hero blocks with product-specific artifacts or real data states."
        ),
    }


def build_typed_taste_rubrics(
    taste_vector: dict[str, float],
    html_stats: np.ndarray | None,
    brief: dict[str, object],
    *,
    slop_score: float = 0.0,
    ux_failures: int = 0,
    avoid_aspects: list[str] | None = None,
) -> dict[str, object]:
    """Emit typed 5-aspect RubSE rubrics and select one non-avoided highest-priority target."""
    avoided = {str(item).strip() for item in (avoid_aspects or [])}
    tokens = dict(brief.get("tokens", {})) if isinstance(brief.get("tokens"), dict) else {}
    exemplars = brief.get("exemplars", [])
    top_label = str(exemplars[0]["label"]) if isinstance(exemplars, list) and exemplars else "target brief"

    stats = html_stats if (html_stats is not None and len(html_stats) >= 5) else np.zeros(10, dtype=np.float32)
    card_density = float(stats[0])
    badge_density = float(stats[1])
    gradient_use = float(stats[2])
    three_col_grid = float(stats[3])
    centered_hero = float(stats[4])

    density_pref = float(taste_vector.get("density", 0.0))
    warmth_pref = float(taste_vector.get("warmth", 0.0))
    type_pref = float(taste_vector.get("typographic_voice", 0.0))

    candidates: list[dict[str, object]] = [
        {
            "aspect": "completeness",
            "priority": round(min(1.0, 0.25 + 0.35 * ux_failures), 3),
            "target": "Interactive workflow controls and data integrity",
            "action": (
                f"Fix {ux_failures} UX/logic failure(s) so every visible control mutates real state and counts match."
                if ux_failures > 0
                else "Confirm every visible button, tab, link, and count matches real product behavior."
            ),
        },
        {
            "aspect": "layout_geometry",
            "priority": round(min(1.0, 0.20 + 0.40 * three_col_grid + 0.25 * centered_hero), 3),
            "target": "Section geometry and focal asymmetry",
            "action": (
                "Break the centered hero and uniform 3-column card grid into asymmetric spans aligned to the brief topology."
                if (three_col_grid > 0.3 or centered_hero > 0.3)
                else f"Reinforce grid alignment and visual anchor rhythm inspired by {top_label}."
            ),
        },
        {
            "aspect": "spacing_density",
            "priority": round(min(1.0, 0.20 + 0.35 * card_density + 0.20 * abs(density_pref)), 3),
            "target": "Whitespace rhythm and content density",
            "action": (
                "Reduce nested card density and open breathing room between major sections."
                if density_pref < 0.0
                else "Tighten vertical rhythm and align dense data rows onto a crisp tabular grid."
            ),
        },
        {
            "aspect": "typography_text",
            "priority": round(min(1.0, 0.20 + 0.30 * abs(type_pref) + 0.25 * badge_density), 3),
            "target": "Type scale hierarchy and micro-copy restraint",
            "action": (
                f"Use {tokens.get('font_display', 'primary display font')} with stronger heading-to-body contrast and remove decorative eyebrows."
                if badge_density > 0.2
                else f"Sharpen heading-to-body scale using {tokens.get('font_display', 'primary display font')} and keep prose concise."
            ),
        },
        {
            "aspect": "styling_visual",
            "priority": round(min(1.0, 0.18 + 0.45 * max(slop_score, gradient_use) + 0.15 * abs(warmth_pref)), 3),
            "target": "Surface polarity, palette discipline, and border restraint",
            "action": (
                f"Strip cliché gradients/glows and anchor surfaces to bg={tokens.get('bg', '-')} and accent={tokens.get('accent', '-')}."
                if (slop_score >= 0.45 or gradient_use > 0.3)
                else f"Tune tonal surface steps and hairline contrast around bg={tokens.get('bg', '-')} and accent={tokens.get('accent', '-')}."
            ),
        },
    ]

    ranked = sorted(candidates, key=lambda item: float(item["priority"]), reverse=True)
    selected = next((item for item in ranked if str(item["aspect"]) not in avoided), ranked[0])
    taste_shifts = [f"[{item['aspect']}] {item['action']}" for item in ranked[:3]]
    return {
        "aspects": list(RUBSE_ASPECTS),
        "selected_rubric": selected,
        "typed_rubrics": ranked,
        "taste_shifts": taste_shifts,
    }
