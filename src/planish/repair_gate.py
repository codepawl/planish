"""Dual-gate accept/rollback controller implementing IterUI + RubSE repair hygiene."""

from __future__ import annotations


def evaluate_repair_round(
    baseline: dict[str, object],
    candidate: dict[str, object],
    *,
    round_index: int,
    max_rounds: int = 3,
    attempted_target: str = "",
    avoid_targets: list[str] | None = None,
) -> dict[str, object]:
    """Accept a repair pass only when zero regression gates fire and a target metric improves."""
    base_vdet = float(baseline.get("v_det", 0.0))
    cand_vdet = float(candidate.get("v_det", base_vdet))
    base_findings = int(baseline.get("n_findings", 0))
    cand_findings = int(candidate.get("n_findings", base_findings))
    base_ux_hard = int(baseline.get("ux_hard_failures", 0))
    cand_ux_hard = int(candidate.get("ux_hard_failures", base_ux_hard))
    base_ux_score = float(baseline.get("ux_score", 1.0))
    cand_ux_score = float(candidate.get("ux_score", base_ux_score))
    base_slop = float(baseline.get("slop_prob", 0.0))
    cand_slop = float(candidate.get("slop_prob", base_slop))
    base_maya = float(baseline.get("u_maya", 0.5))
    cand_maya = float(candidate.get("u_maya", base_maya))
    base_abs = float(baseline.get("position_absolute_ratio", 0.0))
    cand_abs = float(candidate.get("position_absolute_ratio", base_abs))
    pairwise_pref_win = candidate.get("pairwise_pref_win")

    regressions: list[str] = []
    if cand_vdet < base_vdet - 0.02:
        regressions.append(f"craft_vdet_regression ({base_vdet:.3f} -> {cand_vdet:.3f})")
    if cand_findings > base_findings:
        regressions.append(f"loupe_findings_regression ({base_findings} -> {cand_findings})")
    if cand_ux_hard > base_ux_hard:
        regressions.append(f"ux_hard_failures_regression ({base_ux_hard} -> {cand_ux_hard})")
    if cand_abs - base_abs > 0.15:
        regressions.append(f"position_absolute_exploit ({base_abs:.3f} -> {cand_abs:.3f})")

    improvements: list[str] = []
    if cand_findings < base_findings:
        improvements.append(f"loupe_findings ({base_findings} -> {cand_findings})")
    if cand_vdet > base_vdet + 0.01:
        improvements.append(f"craft_vdet ({base_vdet:.3f} -> {cand_vdet:.3f})")
    if cand_ux_hard < base_ux_hard:
        improvements.append(f"ux_hard_failures ({base_ux_hard} -> {cand_ux_hard})")
    if cand_ux_score > base_ux_score + 0.02:
        improvements.append(f"ux_score ({base_ux_score:.3f} -> {cand_ux_score:.3f})")
    if cand_slop < base_slop - 0.03:
        improvements.append(f"slop_prob ({base_slop:.3f} -> {cand_slop:.3f})")
    if cand_maya > base_maya + 0.02:
        improvements.append(f"u_maya ({base_maya:.3f} -> {cand_maya:.3f})")
    if pairwise_pref_win is True:
        improvements.append("clean_pixel_pairwise_pref_win")

    accepted = (len(regressions) == 0) and (len(improvements) > 0) and (pairwise_pref_win is not False)
    decision = "accept" if accepted else "rollback"

    updated_avoid = list(avoid_targets or [])
    if attempted_target and attempted_target not in updated_avoid:
        updated_avoid.append(attempted_target)

    all_hard_clean = (cand_findings == 0) and (cand_ux_hard == 0) if accepted else ((base_findings == 0) and (base_ux_hard == 0))
    should_stop = (round_index >= max_rounds) or (all_hard_clean and cand_slop < 0.25 and accepted)
    if round_index >= max_rounds:
        stop_reason = "max_rounds_reached"
    elif should_stop:
        stop_reason = "all_gates_clean"
    else:
        stop_reason = ""

    return {
        "round_index": int(round_index),
        "max_rounds": int(max_rounds),
        "decision": decision,
        "accepted": accepted,
        "regressions": regressions,
        "improvements": improvements,
        "should_stop": should_stop,
        "stop_reason": stop_reason,
        "avoid_targets": updated_avoid,
    }
