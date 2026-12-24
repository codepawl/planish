"""Deterministic anti-slop auditing for UI HTML and LLM text communication.

Pure Python standard library with zero PyTorch or network dependencies so both
`TasteStore` and external agent communication pipelines can share one scorer.
"""

from __future__ import annotations

import html
import re

AI_BUZZWORDS: tuple[str, ...] = (
    "delve",
    "tapestry",
    "seamless",
    "seamlessly",
    "elevate",
    "supercharge",
    "reimagined",
    "unleash",
    "empower",
    "game-changer",
    "cutting-edge",
    "effortlessly",
    "holistic",
    "synergy",
    "revolutionize",
    "next-generation",
    "built for modern teams",
    "unlock the power",
    "crafted with precision",
)

CONTRAST_PATTERNS: tuple[re.Pattern[str], ...] = (  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    re.compile(r"\bnot\s+just\b[^.!?\n]{1,60},\s*(?:it'?s|they'?re|we'?re|that'?s)\b", re.IGNORECASE),
    re.compile(r"\bmore\s+than\s+just\b", re.IGNORECASE),
    re.compile(r"\bisn'?t\s+just\b", re.IGNORECASE),
    re.compile(r"\bnot\s+only\b[^.!?\n]{1,80}\bbut\s+also\b", re.IGNORECASE),
)

OPENER_PATTERNS: tuple[re.Pattern[str], ...] = (  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    re.compile(r"\bin\s+today'?s\s+fast-paced\b", re.IGNORECASE),
    re.compile(r"\bimagine\s+a\s+world\b", re.IGNORECASE),
    re.compile(r"\bwelcome\s+to\s+the\s+future\b", re.IGNORECASE),
    re.compile(r"^\s*certainly[!,.\s]", re.IGNORECASE),
    re.compile(r"\bgreat\s+question[!,.\s]", re.IGNORECASE),
)

INDIGO_PURPLE_HEXES: tuple[str, ...] = (
    "#6366f1",
    "#8b5cf6",
    "#a855f7",
    "#7c3aed",
    "#4f46e5",
)

BOLD_BULLET_PATTERN = re.compile(r"^\s*[-*]\s+\*\*[^*\n]{2,48}:\*\*", re.MULTILINE)
EYEBROW_CLASS_PATTERN = re.compile(
    r'class\s*=\s*["\'][^"\']*\b(?:eyebrow|kicker|overline|supertitle)\b[^"\']*["\']',
    re.IGNORECASE,
)
EYEBROW_BEFORE_HEADING_PATTERN = re.compile(
    r"<(?:span|div|p)\b[^>]*>\s*([^<]{2,56})\s*</(?:span|div|p)>\s*(?:<!--.*?-->\s*)*<h[12]\b",
    re.IGNORECASE | re.DOTALL,
)
EYEBROW_MARKER_PATTERN = re.compile(r"^(?:\d{2}\s*//|v\d+\.\d+|new\b|introducing\b|beta\b)", re.IGNORECASE)
CHIP_CLASS_PATTERN = re.compile(
    r'<(?:span|div|p|label)\b[^>]*class\s*=\s*["\'][^"\']*\b(?:chip|pill|badge|tag)\b[^"\']*["\']',
    re.IGNORECASE,
)
PILL_RADIUS_CSS_PATTERN = re.compile(
    r"\.(?:[a-z0-9_-]*(?:chip|pill|badge|tag|eyebrow|kicker|status|dot)[a-z0-9_-]*)\s*\{[^}]*border-radius\s*:\s*(?:999|9999)px",
    re.IGNORECASE | re.DOTALL,
)
PULSE_DOT_PATTERN = re.compile(
    r"animation\s*:\s*[^;]*(?:pulse|ping|blink|glow)",
    re.IGNORECASE,
)


def _strip_markup_to_visible_text(html_text: str) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    cleaned = re.sub(r"<!--.*?-->", " ", html_text, flags=re.DOTALL)
    cleaned = re.sub(r"<style\b[^>]*>.*?</style>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<svg\b[^>]*>.*?</svg>", " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    unescaped = html.unescape(cleaned)
    return re.sub(r"\s+", " ", unescaped).strip()


def audit_text_slop(text: str) -> dict[str, object]:
    """Detect common LLM communication slop in prose, chat, docs, or UI copy."""
    normalized = text.strip()
    lowered = normalized.lower()
    words = re.findall(r"\b[\w'-]+\b", normalized)
    word_count = len(words)

    buzzword_hits: list[str] = []
    for phrase in AI_BUZZWORDS:
        match_count = len(re.findall(r"\b" + re.escape(phrase) + r"\b", lowered))
        if match_count > 0:
            buzzword_hits.extend([phrase] * match_count)

    contrast_hits = sum(len(pattern.findall(normalized)) for pattern in CONTRAST_PATTERNS)
    opener_hits = sum(len(pattern.findall(normalized)) for pattern in OPENER_PATTERNS)
    em_dash_count = normalized.count("\u2014")
    bold_bullet_count = len(BOLD_BULLET_PATTERN.findall(normalized))

    em_dash_threshold = max(2, int((word_count / 200.0) * 2)) if word_count > 0 else 2
    excess_em_dashes = max(0, em_dash_count - em_dash_threshold + 1) if em_dash_count >= em_dash_threshold else 0

    raw_penalty = (
        0.14 * min(len(buzzword_hits), 5)
        + 0.22 * min(contrast_hits, 3)
        + 0.20 * min(opener_hits, 2)
        + 0.12 * min(excess_em_dashes, 3)
        + (0.18 if bold_bullet_count >= 4 else 0.0)
    )
    text_slop_score = round(float(min(1.0, max(0.0, raw_penalty))), 4)

    repairs: list[str] = []
    if buzzword_hits:
        unique_hits = sorted(set(buzzword_hits))[:5]
        repairs.append(f"Remove AI buzzword(s): {', '.join(unique_hits)}.")
    if contrast_hits > 0:
        repairs.append(f"Replace {contrast_hits} formulaic contrast phrase(s) ('not just X, it's Y') with direct statements.")
    if opener_hits > 0:
        repairs.append("Delete throat-clearing filler openers and lead with the concrete point.")
    if excess_em_dashes > 0:
        repairs.append(f"Reduce em-dash usage ({em_dash_count} found); split into clean sentences.")
    if bold_bullet_count >= 4:
        repairs.append(f"Break up stacked bold-colon bullet essay ({bold_bullet_count} items) into terse plain prose or a table.")

    return {
        "text_slop_score": text_slop_score,
        "word_count": word_count,
        "buzzword_hits": buzzword_hits,
        "contrast_hits": contrast_hits,
        "opener_hits": opener_hits,
        "em_dash_count": em_dash_count,
        "bold_bullet_count": bold_bullet_count,
        "repairs": repairs,
    }


def _count_eyebrows(html_text: str) -> int:
    class_hits = len(EYEBROW_CLASS_PATTERN.findall(html_text))
    heuristic_hits = 0
    for matched_text in EYEBROW_BEFORE_HEADING_PATTERN.findall(html_text):
        cleaned = re.sub(r"\s+", " ", html.unescape(matched_text)).strip()
        if not cleaned or len(cleaned) > 52:
            continue
        is_all_caps = cleaned.upper() == cleaned and any(character.isalpha() for character in cleaned)
        is_marker = bool(EYEBROW_MARKER_PATTERN.search(cleaned))
        if is_all_caps or is_marker:
            heuristic_hits += 1
    return max(class_hits, heuristic_hits)


def audit_ui_slop(
    html_text: str,
    *,
    max_words: int = 380,
    max_eyebrows: int = 0,
    max_chips: int = 1,
    allow_reference_effects: bool = False,
) -> dict[str, object]:
    """Audit single-file HTML for decorative UI micro-slop and copy verbosity."""
    visible_text = _strip_markup_to_visible_text(html_text)
    text_audit = audit_text_slop(visible_text)
    word_count = int(text_audit["word_count"])

    eyebrow_count = _count_eyebrows(html_text)
    chip_element_count = len(CHIP_CLASS_PATTERN.findall(html_text))
    pill_css_count = len(PILL_RADIUS_CSS_PATTERN.findall(html_text))
    chip_count = max(chip_element_count, pill_css_count)
    pulse_dot_count = len(PULSE_DOT_PATTERN.findall(html_text))

    lowered = html_text.lower()
    indigo_purple_hits = sum(1 for color_hex in INDIGO_PURPLE_HEXES if color_hex in lowered)
    has_gradient = int("linear-gradient" in lowered or "radial-gradient" in lowered)
    box_shadow_count = len(re.findall(r"box-shadow\s*:", lowered))

    excess_eyebrows = max(0, eyebrow_count - max_eyebrows)
    excess_chips = max(0, chip_count - max_chips)
    word_overage_ratio = max(0.0, (word_count - max_words) / float(max(1, max_words)))

    penalty = (
        0.18 * min(excess_eyebrows, 3)
        + 0.10 * min(excess_chips, 4)
        + (0.14 if pulse_dot_count > 0 else 0.0)
        + 0.35 * min(word_overage_ratio, 1.0)
        + 0.25 * float(text_audit["text_slop_score"])
    )
    if not allow_reference_effects:
        penalty += (
            (0.18 if indigo_purple_hits > 0 else 0.0)
            + (0.10 if has_gradient else 0.0)
            + (0.10 if box_shadow_count >= 4 else 0.0)
        )
    ui_slop_penalty = round(float(min(1.0, max(0.0, penalty))), 4)

    repairs: list[str] = []
    if excess_eyebrows > 0:
        repairs.append(f"Remove {excess_eyebrows} decorative eyebrow/kicker label(s) above headings.")
    if excess_chips > 0:
        repairs.append(f"Remove {excess_chips} decorative pill/chip/badge element(s); use plain inline text.")
    if pulse_dot_count > 0:
        repairs.append("Remove pulsing or blinking status dot animations.")
    if word_count > max_words:
        repairs.append(f"Cut visible copy from {word_count} words down to <= {max_words} words.")
    if not allow_reference_effects and indigo_purple_hits > 0:
        repairs.append("Replace default Tailwind indigo/purple accent hexes with the domain palette.")
    if not allow_reference_effects and box_shadow_count >= 4:
        repairs.append(f"Replace stacked box-shadows ({box_shadow_count} found) with hairline borders or spacing.")
    repairs.extend(list(text_audit["repairs"]))

    return {
        "ui_slop_penalty": ui_slop_penalty,
        "counts": {
            "word_count": word_count,
            "max_words": max_words,
            "eyebrow_count": eyebrow_count,
            "chip_count": chip_count,
            "pulse_dot_count": pulse_dot_count,
            "indigo_purple_hits": indigo_purple_hits,
            "has_gradient": has_gradient,
            "box_shadow_count": box_shadow_count,
        },
        "text_audit": text_audit,
        "repairs": repairs,
    }
