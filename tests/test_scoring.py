"""Unit tests for planish scoring monotonicity, boundaries, variance, and UI features."""

from __future__ import annotations

import numpy as np

from planish.scoring import (
    craft_matched_swap_weight,
    hard_filter_score,
    maya_utility_additive,
    maya_utility_multiplicative,
    monotonic_lexicographic_score,
    unclipped_buggy_gate_score,
)
from planish.ui_features import compute_loupe_vdet, fuse_dual_density
from planish.variance import (
    kendalls_w,
    pairwise_rank_agreement,
    vessel_shared_variance,
)


def test_monotonic_score_strictly_increases_with_craft() -> None:
    rng = np.random.default_rng(42)
    fc_grid = np.linspace(0.0, 1.0, 101)
    for _ in range(1000):
        ut = float(rng.uniform(-0.5, 1.5))
        um = float(rng.uniform(-0.5, 1.5))
        scores = monotonic_lexicographic_score(fc_grid, ut, um, sigma_ens=0.1)
        diffs = np.diff(scores)
        assert np.all(diffs > 0.0), f"Non-monotonic step for ut={ut}, um={um}"


def test_regression_old_unclipped_gate_exhibits_sign_inversion() -> None:
    good_craft = float(unclipped_buggy_gate_score(0.95, raw_taste=-1.0, raw_maya=-2.0))
    broken_craft = float(unclipped_buggy_gate_score(0.20, raw_taste=-1.0, raw_maya=-2.0))
    assert broken_craft > good_craft

    good_fixed = float(monotonic_lexicographic_score(0.95, -1.0, -2.0))
    broken_fixed = float(monotonic_lexicographic_score(0.20, -1.0, -2.0))
    assert good_fixed > broken_fixed


def test_hard_filter_separates_failing_and_passing() -> None:
    fc = np.array([0.2, 0.74, 0.75, 0.90])
    ut = np.array([1.0, 1.0, 0.1, 0.9])
    um = np.array([1.0, 1.0, 0.0, 0.5])
    scores = hard_filter_score(fc, ut, um, tau_c=0.75)
    assert scores[0] < scores[1] < scores[2] < scores[3]


def test_maya_utilities_stay_bounded_in_unit_interval() -> None:
    rng = np.random.default_rng(7)
    for _ in range(500):
        args = dict(
            d_novel=float(rng.uniform(0.0, 1.5)),
            kappa_u=float(rng.uniform(0.0, 1.0)),
            rho_t=float(rng.uniform(-0.2, 1.2)),
            rho_dot=float(rng.uniform(-0.2, 1.2)),
            rho_u=float(rng.uniform(-0.2, 1.2)),
        )
        m_val = float(maya_utility_multiplicative(**args))
        a_val = float(maya_utility_additive(**args))
        assert 0.0 <= m_val <= 1.0
        assert 0.0 <= a_val <= 1.0

    peak = float(maya_utility_multiplicative(0.4, 0.4, 0.0, 0.0, 0.0))
    assert np.isclose(peak, 1.0)


def test_craft_matched_swap_weight_behavior() -> None:
    assert np.isclose(float(craft_matched_swap_weight(0.8, 0.8)), 1.0)
    w_small = float(craft_matched_swap_weight(0.8, 0.75))
    w_large = float(craft_matched_swap_weight(0.95, 0.25))
    assert w_small > 0.7
    assert w_large < 0.02


def test_variance_perfect_consensus_vs_opposing_raters() -> None:
    perfect = np.array(
        [
            [1.0, 2.0, 10.0],
            [2.0, 4.0, 20.0],
            [3.0, 6.0, 30.0],
            [4.0, 8.0, 40.0],
            [5.0, 10.0, 50.0],
        ]
    )
    assert np.isclose(kendalls_w(perfect), 1.0)
    agree = pairwise_rank_agreement(perfect)
    assert np.isclose(agree["mean_pairwise_spearman"], 1.0)
    assert np.isclose(agree["pairwise_order_agreement"], 1.0)
    vessel = vessel_shared_variance(perfect)
    assert np.isclose(vessel["r2_shared_mean"], 1.0)

    divergent = np.array(
        [
            [1.0, 5.0, 2.0, 4.0],
            [2.0, 4.0, 5.0, 1.0],
            [3.0, 3.0, 1.0, 5.0],
            [4.0, 2.0, 4.0, 2.0],
            [5.0, 1.0, 3.0, 3.0],
        ]
    )
    vessel_div = vessel_shared_variance(divergent)
    assert vessel_div["r2_shared_mean"] is not None
    assert vessel_div["r2_shared_mean"] < 0.2


def test_loupe_vdet_separates_findings_from_warnings() -> None:
    advisory_only = {
        "viewports": [
            {
                "base": {
                    "findings": [],
                    "warnings": [
                        {"kind": "minor-note", "selector": "a", "message": "m1"},
                        {"kind": "minor-note", "selector": "b", "message": "m2"},
                        {"kind": "minor-note", "selector": "c", "message": "m3"},
                        {"kind": "minor-note", "selector": "d", "message": "m4"},
                    ],
                }
            }
        ]
    }
    res_warn = compute_loupe_vdet(advisory_only)
    assert res_warn["n_findings"] == 0
    assert res_warn["n_warnings"] == 4
    assert res_warn["hard_fail"] is False
    assert res_warn["passed"] is True
    assert np.isclose(float(res_warn["warning_penalty"]), 0.06)
    assert float(res_warn["v_det"]) > 0.90

    hard_case = {
        "viewports": [
            {
                "base": {
                    "findings": [{"kind": "contrast-check", "selector": "h1", "message": "1.2:1"}],
                    "warnings": [],
                }
            }
        ]
    }
    res_hard = compute_loupe_vdet(hard_case)
    assert res_hard["n_findings"] == 1
    assert res_hard["hard_fail"] is True
    assert res_hard["passed"] is False
    assert res_hard["finding_counts"] == {"contrast-check": 1}


def test_fuse_dual_density_modes_and_bounds() -> None:
    struct_scores = np.array([0.0, 0.75, 1.0])
    surf_scores = np.array([1.0, 0.12, 0.0])
    weighted = fuse_dual_density(struct_scores, surf_scores, mode="weighted", weight_struct=0.65)
    maximum = fuse_dual_density(struct_scores, surf_scores, mode="max")
    geometric = fuse_dual_density(struct_scores, surf_scores, mode="geometric", weight_struct=0.65)
    for result in (weighted, maximum, geometric):
        assert np.all((result >= 0.0) & (result <= 1.0))
    assert np.isclose(weighted[1], 0.65 * 0.75 + 0.35 * 0.12)
    assert np.isclose(maximum[1], 0.75)
    assert geometric[1] < weighted[1]
