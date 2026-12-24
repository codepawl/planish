"""Interactive UX auditing, nonsense UI detection, and non-optimal-path walkthrough checklists."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

PLACEHOLDER_PATTERNS = (
    ("lorem_ipsum", re.compile(r"\blorem\s+ipsum\b|\bdolor\s+sit\s+amet\b", re.IGNORECASE)),
    ("placeholder_copy", re.compile(r"\bplaceholder\s+text\b|\binsert\s+text\s+here\b|\bsample\s+description\b", re.IGNORECASE)),
    ("coming_soon", re.compile(r"\bcoming\s+soon\b", re.IGNORECASE)),
    ("todo_marker", re.compile(r"\b(?:TODO|TBD|FIXME)\b")),
    ("fake_brand_or_person", re.compile(r"\b(?:acme\s+corp|john\s+doe|jane\s+doe)\b", re.IGNORECASE)),
)

COUNT_CLAIM_RE = re.compile(
    r"\b(?:showing|displaying|total\s*:?)\s+(\d+)\s+(items?|orders?|results?|rows?|tasks?|users?|projects?|cards?|entries|records?|products?)\b",
    re.IGNORECASE,
)

DEAD_HREF_RE = re.compile(r"^\s*(?:#|javascript\s*:\s*void\(0\)|javascript\s*:)\s*$", re.IGNORECASE)
ACTION_ALERT_RE = re.compile(r"\balert\s*\(", re.IGNORECASE)
POSITION_ABS_RE = re.compile(r"position\s*:\s*absolute\b", re.IGNORECASE)
POSITION_ANY_RE = re.compile(r"position\s*:\s*(?:static|relative|absolute|fixed|sticky)\b", re.IGNORECASE)


class _UxHtmlScanner(HTMLParser):
    """Lightweight stdlib scanner extracting controls, visible text, and list/table counts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_style = False
        self._in_script = False
        self.style_blocks: list[str] = []
        self.script_blocks: list[str] = []
        self.inline_styles: list[str] = []
        self.text_chunks: list[str] = []
        self.controls: list[dict[str, object]] = []
        self._active_control: dict[str, object] | None = None
        self.count_containers: list[tuple[str, int]] = []
        self._container_stack: list[dict[str, object]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        attr_map = {key.lower(): (value or "") for key, value in attrs}
        if "style" in attr_map:
            self.inline_styles.append(attr_map["style"])

        if tag_lower in ("script", "style", "noscript"):
            self._skip_depth += 1
            if tag_lower == "style":
                self._in_style = True
            elif tag_lower == "script":
                self._in_script = True
            return

        if tag_lower in ("ul", "ol", "tbody"):
            self._container_stack.append({"tag": tag_lower, "items": 0})
        elif tag_lower == "li" and self._container_stack and self._container_stack[-1]["tag"] in ("ul", "ol"):
            self._container_stack[-1]["items"] = int(self._container_stack[-1]["items"]) + 1
        elif tag_lower == "tr" and self._container_stack and self._container_stack[-1]["tag"] == "tbody":
            self._container_stack[-1]["items"] = int(self._container_stack[-1]["items"]) + 1

        if tag_lower in ("button", "a"):
            self._active_control = {
                "tag": tag_lower,
                "href": attr_map.get("href", ""),
                "role": attr_map.get("role", ""),
                "aria_label": attr_map.get("aria-label", "").strip(),
                "title": attr_map.get("title", "").strip(),
                "onclick": attr_map.get("onclick", ""),
                "text_parts": [],
            }

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
            if tag_lower == "style":
                self._in_style = False
            elif tag_lower == "script":
                self._in_script = False
            return

        if tag_lower in ("ul", "ol", "tbody") and self._container_stack:
            if self._container_stack[-1]["tag"] == tag_lower:
                entry = self._container_stack.pop()
                item_count = int(entry["items"])
                if item_count > 0:
                    self.count_containers.append((tag_lower, item_count))

        if tag_lower in ("button", "a") and self._active_control is not None and self._active_control["tag"] == tag_lower:
            self.controls.append(self._active_control)
            self._active_control = None

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.style_blocks.append(data)
            return
        if self._in_script:
            self.script_blocks.append(data)
            return
        if self._skip_depth > 0:
            return
        stripped = data.strip()
        if stripped:
            self.text_chunks.append(stripped)
            if self._active_control is not None:
                parts = self._active_control["text_parts"]
                assert isinstance(parts, list)
                parts.append(stripped)


def _find_count_mismatches(visible_text: str, containers: list[tuple[str, int]]) -> list[dict[str, object]]:
    mismatches: list[dict[str, object]] = []
    if len(containers) != 1:
        # Compare only when there is one unambiguous list/table container on the page.
        return mismatches
    container_tag, actual_count = containers[0]
    for match in COUNT_CLAIM_RE.finditer(visible_text):
        claimed = int(match.group(1))
        noun = match.group(2)
        if claimed != actual_count:
            mismatches.append(
                {
                    "claimed": claimed,
                    "actual": actual_count,
                    "unit": noun,
                    "container": container_tag,
                    "snippet": match.group(0),
                }
            )
    return mismatches


def audit_ux_static(html_text: str) -> dict[str, object]:
    """Audit HTML source for placeholder nonsense, count mismatches, fake alert stubs, and a11y gaps."""
    scanner = _UxHtmlScanner()
    scanner.feed(html_text or "")
    visible_text = " ".join(scanner.text_chunks)

    placeholders: list[dict[str, str]] = []  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    for kind, pattern in PLACEHOLDER_PATTERNS:
        match = pattern.search(visible_text)
        if match:
            placeholders.append({"kind": kind, "snippet": match.group(0)})

    count_mismatches = _find_count_mismatches(visible_text, scanner.count_containers)
    dead_links: list[dict[str, str]] = []  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    fake_alert_handlers: list[dict[str, str]] = []  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    missing_labels: list[dict[str, str]] = []  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type

    for control in scanner.controls:
        tag = str(control["tag"])
        href = str(control["href"])
        role = str(control["role"])
        label = " ".join(list(control["text_parts"])).strip()  # type: ignore[arg-type]
        accessible_name = label or str(control["aria_label"]) or str(control["title"])
        onclick = str(control["onclick"])

        if not accessible_name:
            missing_labels.append({"tag": tag, "href": href})
        if tag == "a" and DEAD_HREF_RE.match(href) and role not in ("button", "tab") and not onclick:
            dead_links.append({"label": accessible_name or "(unlabeled)", "href": href})
        if ACTION_ALERT_RE.search(onclick):
            fake_alert_handlers.append({"label": accessible_name or "(unlabeled)", "source": "inline_onclick"})

    all_css = "\n".join(scanner.style_blocks + scanner.inline_styles)
    abs_hits = len(POSITION_ABS_RE.findall(all_css))
    pos_total = len(POSITION_ANY_RE.findall(all_css))
    position_absolute_ratio = round(abs_hits / float(pos_total), 4) if pos_total > 0 else 0.0

    # Check inline script blocks for alert() stubs alongside action keywords.
    joined_scripts = "\n".join(scanner.script_blocks)
    script_alert_count = len(ACTION_ALERT_RE.findall(joined_scripts))

    return {
        "placeholder_hits": placeholders,
        "count_mismatches": count_mismatches,
        "dead_links": dead_links,
        "fake_alert_handlers": fake_alert_handlers,
        "script_alert_count": script_alert_count,
        "missing_accessible_labels": missing_labels,
        "position_absolute_ratio": position_absolute_ratio,
        "controls_scanned": len(scanner.controls),
        "list_containers_found": len(scanner.count_containers),
    }


def _resolve_probe_script() -> Path:
    return Path(__file__).resolve().parent / "scripts" / "probe_ux_asg.mjs"


def _run_live_asg_probe(
    target: str,
    *,
    max_controls: int = 24,
    loupe_bin: str | None = None,
) -> dict[str, object]:
    node_path = shutil.which("node")
    resolved_loupe = loupe_bin or os.environ.get("LOUPE_BIN", "").strip()
    if not node_path or not resolved_loupe:
        return {"available": False, "reason": "node or LOUPE_BIN not configured."}
    script_path = _resolve_probe_script()
    if not script_path.is_file():
        return {"available": False, "reason": f"Probe script missing: {script_path}"}

    is_url = target.startswith(("http://", "https://"))
    flag = "--url" if is_url else "--file"
    env = dict(os.environ)
    env["LOUPE_BIN"] = resolved_loupe
    try:
        completed = subprocess.run(
            [node_path, str(script_path), flag, target, "--max-controls", str(int(max_controls))],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"available": True, "ok": False, "reason": "probe_ux_asg timed out after 60s."}
    if completed.returncode != 0:
        return {
            "available": True,
            "ok": False,
            "reason": (completed.stderr or completed.stdout)[:300],
        }
    try:
        payload = json.loads(completed.stdout.strip())
    except json.JSONDecodeError as error:
        return {"available": True, "ok": False, "reason": f"Invalid JSON from probe: {error}"}
    return {"available": True, "ok": True, **payload}


def _build_walkthrough_checklist() -> list[str]:
    return [
        "Verify whether a first-time user can identify the primary action within 5 seconds without reading tooltips.",
        "Trace the least-obvious failure path (empty state, invalid input, cancel/back) instead of only the happy path.",
        "Confirm every visible KPI, chart label, and item counter agrees with the underlying rows shown on screen.",
        "Note: Use LLM walkthroughs for defect detection only. Never trust LLM scalar severity rankings (Krippendorff alpha near 0).",
    ]


def audit_ux(
    target: str,
    *,
    run_live: bool = True,
    max_controls: int = 24,
    loupe_bin: str | None = None,
) -> dict[str, object]:
    """Run static nonsense checks plus optional live Playwright ASG state-graph probing."""
    target_str = str(target).strip()
    is_url = target_str.startswith(("http://", "https://"))
    static_report: dict[str, object] | None = None
    if not is_url and Path(target_str).is_file():
        html_text = Path(target_str).read_text(encoding="utf-8", errors="replace")
        static_report = audit_ux_static(html_text)

    live_report: dict[str, object] | None = None
    if run_live:
        live_report = _run_live_asg_probe(target_str, max_controls=max_controls, loupe_bin=loupe_bin)

    hard_failures: list[str] = []
    warnings: list[str] = []

    if static_report is not None:
        for item in list(static_report["placeholder_hits"]):  # type: ignore[arg-type]
            hard_failures.append(f"placeholder:{item['kind']} ('{item['snippet']}')")
        for item in list(static_report["count_mismatches"]):  # type: ignore[arg-type]
            hard_failures.append(
                f"count_mismatch: claimed {item['claimed']} {item['unit']} vs actual {item['actual']} in <{item['container']}>"
            )
        for item in list(static_report["fake_alert_handlers"]):  # type: ignore[arg-type]
            hard_failures.append(f"fake_alert_handler: {item['label']}")
        for item in list(static_report["missing_accessible_labels"]):  # type: ignore[arg-type]
            hard_failures.append(f"missing_accessible_label: <{item['tag']}>")
        for item in list(static_report["dead_links"]):  # type: ignore[arg-type]
            warnings.append(f"dead_anchor: {item['label']} ({item['href']})")
        abs_ratio = float(static_report["position_absolute_ratio"])
        if abs_ratio > 0.25:
            warnings.append(f"high_position_absolute_ratio: {abs_ratio:.2f}")

    if live_report is not None and live_report.get("ok"):
        for control_entry in list(live_report.get("dead_controls", [])):  # type: ignore[arg-type]
            hard_failures.append(f"dead_control: '{control_entry['label']}' ({control_entry['reason']})")
        for stub in list(live_report.get("fake_dialog_stubs", [])):  # type: ignore[arg-type]
            hard_failures.append(f"fake_dialog_stub: {stub['type']} on '{stub['trigger_control']}'")
        for error_entry in list(live_report.get("runtime_errors", [])):  # type: ignore[arg-type]
            hard_failures.append(f"runtime_error: {error_entry['kind']} on '{error_entry['control']}' ({error_entry['message'][:80]})")
        for request_entry in list(live_report.get("failed_requests", [])):  # type: ignore[arg-type]
            warnings.append(f"failed_request: {request_entry['status']} {request_entry['url']}")
        for orphan in list(live_report.get("orphan_modals", [])):  # type: ignore[arg-type]
            warnings.append(f"orphan_modal: {orphan}")

    penalty = min(1.0, 0.22 * len(hard_failures) + 0.05 * len(warnings))
    ux_score = round(max(0.0, 1.0 - penalty), 4)
    return {
        "target": target_str,
        "ux_passed": len(hard_failures) == 0,
        "ux_score": ux_score,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "static_audit": static_report,
        "live_asg_probe": live_report,
        "walkthrough_checklist": _build_walkthrough_checklist(),
    }
