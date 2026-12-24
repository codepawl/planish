"""Command-line entry point for planish (`doctor`, `mcp`, `calibrate`, `score`)."""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

from planish import __version__
from planish.anti_slop import audit_text_slop, audit_ui_slop
from planish.calibration import TasteStore, _resolve_loupe_command, load_catalog
from planish.color_fidelity import (
    compute_effect_motion_parity,
    compute_palette_delta_e,
    extract_dominant_palette_from_png,
)
from planish.hub import resolve_checkpoint
from planish.mcp.server import serve_stdio
from planish.motion_fidelity import (
    compute_shader_technique_parity,
    compute_temporal_motion_metrics,
)
from planish.ux_audit import audit_ux


def _cmd_doctor() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    catalog = load_catalog()
    hub_status = resolve_checkpoint(allow_download=False)
    loupe_cmd = _resolve_loupe_command()
    torch_info = {"installed": False, "cuda": False, "device": "none"}
    try:
        import torch

        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
    except ImportError:
        pass

    report = {
        "planish_version": __version__,
        "python": sys.version.split()[0],
        "calibration_templates": len(catalog),
        "loupe_available": loupe_cmd is not None,
        "loupe_command": loupe_cmd,
        "torch": torch_info,
        "huggingface": {
            "repo_id": hub_status.repo_id,
            "checkpoint_available": hub_status.checkpoint_available,
            "backbones": hub_status.backbones,
            "note": hub_status.note,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="planish", description="Factorized craft, taste, and MAYA engine.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("doctor", help="Check local environment, templates, loupe, and HF status.")
    subparsers.add_parser("mcp", help="Start the stdio JSON-RPC 2.0 MCP server.")

    next_parser = subparsers.add_parser("next-pair", help="Get the next calibration A/B pair as JSON.")
    next_parser.add_argument("--workspace", required=True)
    next_parser.add_argument("--context", default="general")

    record_parser = subparsers.add_parser("record", help="Record an A/B choice for a workspace.")
    record_parser.add_argument("--workspace", required=True)
    record_parser.add_argument("--context", default="general")
    record_parser.add_argument("--pair-id", required=True)
    record_parser.add_argument("--winner", required=True, choices=["a", "b", "tie"])
    record_parser.add_argument("--note", default="")

    brief_parser = subparsers.add_parser("brief", help="Export concrete design brief JSON for a workspace.")
    brief_parser.add_argument("--workspace", required=True)
    brief_parser.add_argument("--context", default="general")

    score_parser = subparsers.add_parser("score", help="Score an HTML file or URL with loupe.")
    score_parser.add_argument("target")
    score_parser.add_argument("--workspace", required=True)
    score_parser.add_argument("--context", default="general")

    slop_parser = subparsers.add_parser("audit-slop", help="Audit HTML UI or plain text for AI slop.")
    slop_parser.add_argument("path_or_text")
    slop_parser.add_argument("--mode", choices=["ui", "text"], default="ui")
    slop_parser.add_argument("--max-words", type=int, default=380)
    slop_parser.add_argument(
        "--allow-reference-effects",
        action="store_true",
        help="Skip indigo/gradient/shadow penalties when the reference design uses those primitives.",
    )

    color_parser = subparsers.add_parser(
        "audit-color",
        help="Measure area-weighted CIEDE2000 palette gap and optional CDP effect/motion parity.",
    )
    color_parser.add_argument("ref_png")
    color_parser.add_argument("cand_png")
    color_parser.add_argument("--max-colors", type=int, default=6)
    color_parser.add_argument("--ref-bp", default=None)
    color_parser.add_argument("--cand-bp", default=None)

    motion_parser = subparsers.add_parser(
        "audit-motion",
        help="Verify multi-frame motion liveness, hover visibility, and clean-room WebGL/3D parity.",
    )
    motion_parser.add_argument("--frames", nargs="+", required=True)
    motion_parser.add_argument("--hover-before", default=None)
    motion_parser.add_argument("--hover-after", default=None)
    motion_parser.add_argument("--ref-bp", default=None)
    motion_parser.add_argument("--cand-bp", default=None)

    ux_parser = subparsers.add_parser(
        "audit-ux",
        help="Audit HTML/URL for placeholder nonsense, count mismatches, dead controls, fake alerts, and runtime errors.",
    )
    ux_parser.add_argument("target")
    ux_parser.add_argument("--static-only", action="store_true", help="Skip live Playwright ASG probing.")
    ux_parser.add_argument("--max-controls", type=int, default=24)

    diff_parser = subparsers.add_parser(
        "critique-diff",
        help="Render a target via loupe and emit a visual-diff + craft-repair packet.",
    )
    diff_parser.add_argument("target")
    diff_parser.add_argument("--workspace", required=True)
    diff_parser.add_argument("--context", default="general")
    diff_parser.add_argument("--ref-png", default=None)
    diff_parser.add_argument("--save-proof-dir", default=None)
    diff_parser.add_argument("--max-words", type=int, default=380)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "mcp":
        serve_stdio()
        return 0
    if args.command == "audit-slop":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        candidate_path = Path(args.path_or_text)
        raw_content = (
            candidate_path.read_text(encoding="utf-8", errors="replace")
            if candidate_path.is_file()
            else str(args.path_or_text)
        )
        audit_payload = (
            audit_text_slop(raw_content)
            if args.mode == "text"
            else audit_ui_slop(
                raw_content,
                max_words=args.max_words,
                allow_reference_effects=bool(args.allow_reference_effects),
            )
        )
        print(json.dumps(audit_payload, indent=2))
        return 0
    if args.command == "audit-color":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        ref_swatches = extract_dominant_palette_from_png(Path(args.ref_png), max_colors=args.max_colors)
        cand_swatches = extract_dominant_palette_from_png(Path(args.cand_png), max_colors=args.max_colors)
        report: dict[str, object] = {
            "palette_de2000": compute_palette_delta_e(ref_swatches, cand_swatches),
            "ref_swatches": ref_swatches,
            "cand_swatches": cand_swatches,
        }
        if args.ref_bp and args.cand_bp:
            ref_blueprint = json.loads(Path(args.ref_bp).read_text(encoding="utf-8"))
            cand_blueprint = json.loads(Path(args.cand_bp).read_text(encoding="utf-8"))
            report["effect_motion_parity"] = compute_effect_motion_parity(ref_blueprint, cand_blueprint)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "audit-motion":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        cand_blueprint = (
            json.loads(Path(args.cand_bp).read_text(encoding="utf-8"))
            if args.cand_bp
            else None
        )
        canvas_bbox = None
        if isinstance(cand_blueprint, dict):
            motion_frames = cand_blueprint.get("motion_frames", {})
            if isinstance(motion_frames, dict) and isinstance(motion_frames.get("primary_canvas_bbox"), dict):
                canvas_bbox = motion_frames["primary_canvas_bbox"]
        hover_pair = (
            (Path(args.hover_before), Path(args.hover_after))
            if args.hover_before and args.hover_after
            else None
        )
        motion_metrics = compute_temporal_motion_metrics(
            [Path(item) for item in args.frames],
            hover_pair=hover_pair,
            canvas_bbox=canvas_bbox,
        )
        report_motion: dict[str, object] = {"temporal_motion": motion_metrics}
        if args.ref_bp and isinstance(cand_blueprint, dict):
            ref_blueprint = json.loads(Path(args.ref_bp).read_text(encoding="utf-8"))
            ref_webgl = ref_blueprint.get("webgl_summary", {}) if isinstance(ref_blueprint, dict) else {}
            cand_webgl = cand_blueprint.get("webgl_summary", {})
            runtime_errors = cand_blueprint.get("runtime_errors", [])
            report_motion["shader_technique_parity"] = compute_shader_technique_parity(
                ref_webgl if isinstance(ref_webgl, dict) else {},
                cand_webgl if isinstance(cand_webgl, dict) else {},
                candidate_canvas_alive=bool(motion_metrics["canvas_is_alive"]),
                runtime_error_count=len(runtime_errors) if isinstance(runtime_errors, list) else 0,
            )
        print(json.dumps(report_motion, indent=2))
        return 0
    if args.command == "audit-ux":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        ux_report = audit_ux(
            args.target,
            run_live=not bool(args.static_only),
            max_controls=int(args.max_controls),
        )
        print(json.dumps(ux_report, indent=2))
        return 0

    store = TasteStore()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "next-pair":
        print(json.dumps(store.next_pair(args.workspace, args.context), indent=2))
        return 0
    if args.command == "record":
        print(json.dumps(store.record_choice(args.workspace, args.pair_id, args.winner, context=args.context, note=args.note), indent=2))
        return 0
    if args.command == "brief":
        print(json.dumps(store.export_brief(args.workspace, args.context), indent=2))
        return 0
    if args.command == "score":
        print(json.dumps(store.score_render(args.workspace, args.target, args.context), indent=2))
        return 0
    if args.command == "critique-diff":
        print(
            json.dumps(
                store.score_render(
                    args.workspace,
                    args.target,
                    args.context,
                    reference_png=args.ref_png,
                    save_proof_dir=args.save_proof_dir,
                    max_words=args.max_words,
                ),
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
