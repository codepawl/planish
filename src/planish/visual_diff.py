"""Pure-stdlib visual-diff packet builder and `loupe` finding detail extractor."""

from __future__ import annotations

from planish.anti_slop import audit_ui_slop
from planish.ui_features import compute_loupe_vdet


def _collect_raw_findings(payload: dict[str, object]) -> list[dict[str, object]]:
    collected: list[dict[str, object]] = []
    for key in ("findings", "issues"):
        entries = payload.get(key)
        if isinstance(entries, list):
            collected.extend(entry for entry in entries if isinstance(entry, dict))
    base_node = payload.get("base")
    if isinstance(base_node, dict):
        collected.extend(_collect_raw_findings(base_node))
    for container_key in ("results", "viewports", "states"):
        children = payload.get(container_key)
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    collected.extend(_collect_raw_findings(child))
    return collected


def extract_loupe_finding_details(loupe_payload: dict[str, object]) -> list[dict[str, str]]:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    """Extract deduplicated actionable findings from raw `loupe --format json` output."""
    seen: set[tuple[str, str, str]] = set()
    details: list[dict[str, str]] = []
    for entry in _collect_raw_findings(loupe_payload):
        kind = str(
            entry.get("kind", entry.get("code", entry.get("rule", entry.get("type", "unknown"))))
        ).strip()
        severity = str(entry.get("severity", "warning")).strip().lower()
        selector = str(entry.get("selector", entry.get("target", ""))).strip()
        message = str(entry.get("message", entry.get("detail", entry.get("issue", "")))).strip()
        fix_hint = str(entry.get("fix", entry.get("suggestion", ""))).strip()
        dedupe_key = (kind.lower(), selector, message)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        details.append(
            {
                "kind": kind,
                "severity": severity,
                "selector": selector,
                "message": message,
                "fix": fix_hint,
            }
        )
    return details


def build_visual_diff_packet(
    *,
    html_text: str,
    draft_png_path: str | None = None,
    reference_png_path: str | None = None,
    loupe_payload: dict[str, object] | None = None,
    ux_audit: dict[str, object] | None = None,
    avoid_targets: list[str] | None = None,
    max_words: int = 380,
) -> dict[str, object]:
    """Assemble a single-target critique packet for VLM Visual-Diff -> Craft/UX-Repair loops."""
    finding_details = (
        extract_loupe_finding_details(loupe_payload) if loupe_payload is not None else []
    )
    craft_summary = (
        compute_loupe_vdet(loupe_payload)
        if loupe_payload is not None
        else {"v_det": 1.0, "n_findings": 0, "n_warnings": 0, "passed": True, "hard_fail": False}
    )
    anti_slop = audit_ui_slop(html_text, max_words=max_words)
    n_findings = int(craft_summary["n_findings"])
    ui_slop_penalty = float(anti_slop["ui_slop_penalty"])
    ux_hard_failures = (
        list(ux_audit.get("hard_failures", []))
        if isinstance(ux_audit, dict)
        else []
    )

    avoided = {str(item) for item in (avoid_targets or [])}
    candidate_targets: list[dict[str, str]] = []  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    for item in finding_details:
        candidate_targets.append(
            {
                "channel": "craft_repair",
                "id": f"craft:{item['kind']}:{item['selector']}",
                "summary": f"{item['kind']} [{item['selector'] or 'page'}]: {item['message']}",
            }
        )
    for failure in ux_hard_failures:
        candidate_targets.append(
            {
                "channel": "ux_repair",
                "id": f"ux:{str(failure)[:60]}",
                "summary": str(failure),
            }
        )
    for repair in list(anti_slop["repairs"]):
        candidate_targets.append(
            {
                "channel": "anti_slop_repair",
                "id": f"slop:{str(repair)[:60]}",
                "summary": str(repair),
            }
        )
    selected_target = next(
        (entry for entry in candidate_targets if entry["id"] not in avoided),
        candidate_targets[0] if candidate_targets else None,
    )

    if n_findings > 0:
        next_action = "craft_repair"
    elif ux_hard_failures:
        next_action = "ux_repair"
    elif ui_slop_penalty >= 0.15:
        next_action = "anti_slop_repair"
    elif reference_png_path:
        next_action = "visual_diff_refine"
    else:
        next_action = "done"

    prompt_lines: list[str] = []
    if draft_png_path and reference_png_path:
        prompt_lines.append(
            f"Inspect Image 1 (reference: {reference_png_path}) and Image 2 (draft: {draft_png_path})."
        )
    elif draft_png_path:
        prompt_lines.append(f"Inspect the rendered draft screenshot at {draft_png_path}.")
    elif reference_png_path:
        prompt_lines.append(f"Compare layout, hierarchy, and restraint against reference {reference_png_path}.")

    if selected_target is not None:
        prompt_lines.append(
            f"Single repair target for this round ({selected_target['channel']}): {selected_target['summary']}"
        )
    if finding_details:
        prompt_lines.append("Fix these exact deterministic layout/contrast/alignment findings:")
        for item in finding_details:
            target = f" [{item['selector']}]" if item["selector"] else ""
            fix_suffix = f" Fix: {item['fix']}" if item["fix"] else ""
            prompt_lines.append(f"- ({item['severity']}) {item['kind']}{target}: {item['message']}{fix_suffix}")
    if ux_hard_failures:
        prompt_lines.append("Fix these interactive UX / nonsense defects:")
        for failure in ux_hard_failures:
            prompt_lines.append(f"- {failure}")

    slop_repairs = list(anti_slop["repairs"])
    if slop_repairs:
        prompt_lines.append("Apply these anti-slop repairs:")
        for repair in slop_repairs:
            prompt_lines.append(f"- {repair}")

    if next_action == "visual_diff_refine":
        prompt_lines.append(
            "Close the visual gap in whitespace rhythm, typographic scale, contrast restraint, and "
            "focal hierarchy while keeping brand-neutral copy and zero decorative eyebrows/chips."
        )
    elif next_action == "done":
        prompt_lines.append("Render passes deterministic craft, UX, and anti-slop checks. No repair needed.")

    prompt_lines.append(
        "Judge hygiene: Never draw bounding boxes or text overlays on images passed to the comparative judge."
    )

    return {
        "next_action": next_action,
        "selected_target": selected_target,
        "draft_png_path": draft_png_path,
        "reference_png_path": reference_png_path,
        "craft_summary": {
            "v_det": round(float(craft_summary["v_det"]), 4),
            "n_findings": n_findings,
            "n_warnings": int(craft_summary["n_warnings"]),
            "passed": bool(craft_summary["passed"]),
            "hard_fail": bool(craft_summary["hard_fail"]),
        },
        "finding_details": finding_details,
        "ux_hard_failures": ux_hard_failures,
        "anti_slop": anti_slop,
        "vlm_prompt": "\n".join(prompt_lines),
    }
