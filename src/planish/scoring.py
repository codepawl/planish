"""Scoring equations and ablation baselines for planish.

Provenance tags match ROADMAP.md:
- [Inherited]: smooth sigmoid gate, hinge floor, LCB uncertainty penalty.
- [Novel Hypothesis]: monotonic lexicographic aggregation, multiplicative 4-factor
  U_MAYA, craft-matched SPL swap weight.
"""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    values = np.asarray(x, dtype=np.float64)
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def monotonic_lexicographic_score(
    f_craft: np.ndarray | float,
    u_taste: np.ndarray | float,
    u_maya: np.ndarray | float,
    sigma_ens: np.ndarray | float = 0.0,
    *,
    tau_c: float = 0.75,
    beta: float = 0.08,
    lam0: float = 1.0,
    lam1: float = 1.0,
    lam2: float = 0.5,
    gamma: float = 2.0,
    beta_unc: float = 0.25,
) -> np.ndarray:
    """Compute the [Novel Hypothesis] monotonic lexicographic score.

    Keeps the strictly increasing craft baseline and hinge penalty outside the
    multiplicative gate, and clips u_taste / u_maya to [0, 1] so lowering craft
    can never increase the total score (dS/df_craft >= lam0 > 0).
    """
    fc = np.asarray(f_craft, dtype=np.float64)
    ut = np.clip(np.asarray(u_taste, dtype=np.float64), 0.0, 1.0)
    um = np.clip(np.asarray(u_maya, dtype=np.float64), 0.0, 1.0)
    sig = np.maximum(np.asarray(sigma_ens, dtype=np.float64), 0.0)

    craft_base = lam0 * fc - gamma * np.maximum(0.0, tau_c - fc)
    gate = sigmoid((fc - tau_c) / beta)
    secondary = lam1 * ut + lam2 * um
    return craft_base + gate * secondary - beta_unc * sig


def unclipped_buggy_gate_score(
    f_craft: np.ndarray | float,
    raw_taste: np.ndarray | float,
    raw_maya: np.ndarray | float,
    *,
    tau_c: float = 0.75,
    beta: float = 0.08,
    lam0: float = 1.0,
    lam1: float = 1.0,
    lam2: float = 0.5,
    gamma: float = 0.5,
) -> np.ndarray:
    """Pre-fix gate kept strictly for regression testing of sign inversion.

    When lam0*fc + lam1*raw_taste + lam2*raw_maya is negative, lowering f_craft
    shrinks the gate toward 0 and can artificially RAISE the score.
    """
    fc = np.asarray(f_craft, dtype=np.float64)
    rt = np.asarray(raw_taste, dtype=np.float64)
    rm = np.asarray(raw_maya, dtype=np.float64)
    gate = sigmoid((fc - tau_c) / beta)
    return gate * (lam0 * fc + lam1 * rt + lam2 * rm) - gamma * np.maximum(0.0, tau_c - fc)


def hard_filter_score(
    f_craft: np.ndarray | float,
    u_taste: np.ndarray | float,
    u_maya: np.ndarray | float,
    *,
    tau_c: float = 0.75,
    lam1: float = 1.0,
    lam2: float = 0.5,
) -> np.ndarray:
    """Simple hard-filter ablation baseline.

    Items below tau_c are strictly pushed below passing items and ordered by f_craft.
    Passing items are ordered by lam1 * u_taste + lam2 * u_maya.
    """
    fc = np.asarray(f_craft, dtype=np.float64)
    ut = np.clip(np.asarray(u_taste, dtype=np.float64), 0.0, 1.0)
    um = np.clip(np.asarray(u_maya, dtype=np.float64), 0.0, 1.0)
    passing = lam1 * ut + lam2 * um
    failing = fc - 10.0
    return np.where(fc < tau_c, failing, passing)


def maya_utility_multiplicative(
    d_novel: np.ndarray | float,
    kappa_u: np.ndarray | float,
    rho_t: np.ndarray | float,
    rho_dot: np.ndarray | float = 0.0,
    rho_u: np.ndarray | float = 0.0,
    *,
    sigma_m: float = 0.25,
    eta1: float = 0.8,
    eta2: float = 0.4,
    eta3: float = 0.6,
) -> np.ndarray:
    """[Novel Hypothesis] Bounded multiplicative 4-factor MAYA utility in [0, 1]."""
    dn = np.asarray(d_novel, dtype=np.float64)
    ku = np.asarray(kappa_u, dtype=np.float64)
    rt = np.clip(np.asarray(rho_t, dtype=np.float64), 0.0, 1.0)
    rd = np.clip(np.asarray(rho_dot, dtype=np.float64), 0.0, 1.0)
    ru = np.clip(np.asarray(rho_u, dtype=np.float64), 0.0, 1.0)

    peak = np.exp(-((dn - ku) ** 2) / (2.0 * sigma_m**2))
    sat_term = np.maximum(0.0, 1.0 - eta1 * rt)
    vel_term = np.maximum(0.0, 1.0 - eta2 * rd)
    user_term = np.maximum(0.0, 1.0 - eta3 * ru)
    return np.clip(peak * sat_term * vel_term * user_term, 0.0, 1.0)


def maya_utility_additive(
    d_novel: np.ndarray | float,
    kappa_u: np.ndarray | float,
    rho_t: np.ndarray | float,
    rho_dot: np.ndarray | float = 0.0,
    rho_u: np.ndarray | float = 0.0,
    *,
    sigma_m: float = 0.25,
    w_sat: float = 0.4,
    w_vel: float = 0.2,
    w_user: float = 0.3,
) -> np.ndarray:
    """[Baseline] Bounded additive MAYA utility in [0, 1] for ablation."""
    dn = np.asarray(d_novel, dtype=np.float64)
    ku = np.asarray(kappa_u, dtype=np.float64)
    rt = np.clip(np.asarray(rho_t, dtype=np.float64), 0.0, 1.0)
    rd = np.clip(np.asarray(rho_dot, dtype=np.float64), 0.0, 1.0)
    ru = np.clip(np.asarray(rho_u, dtype=np.float64), 0.0, 1.0)

    peak = np.exp(-((dn - ku) ** 2) / (2.0 * sigma_m**2))
    return np.clip(peak - w_sat * rt - w_vel * rd - w_user * ru, 0.0, 1.0)


def craft_matched_swap_weight(
    f_craft_pos: np.ndarray | float,
    f_craft_neg: np.ndarray | float,
    *,
    alpha_cm: float = 6.0,
) -> np.ndarray:
    """[Novel Hypothesis] Exponential craft-match weight for SPL swap-mirroring."""
    pos = np.asarray(f_craft_pos, dtype=np.float64)
    neg = np.asarray(f_craft_neg, dtype=np.float64)
    return np.exp(-alpha_cm * np.abs(pos - neg))
