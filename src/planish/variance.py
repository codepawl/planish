"""Inter-rater agreement and Vessel-style shared-vs-private decomposition."""

from __future__ import annotations

import numpy as np


def _pearson_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    """Compute Pearson correlation on finite overlapping entries, returning None if degenerate."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return None
    x = a[mask]
    y = b[mask]
    sx = np.std(x)
    sy = np.std(y)
    if sx == 0.0 or sy == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    """Compute Spearman rank correlation without external scipy dependency."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return None
    ra = _average_ranks(a[mask])
    rb = _average_ranks(b[mask])
    return _pearson_safe(ra, rb)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign average ranks (1-based) handling ties identically to scipy rankdata."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(values, dtype=np.float64)
    n = len(values)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pairwise_rank_agreement(ratings: np.ndarray) -> dict[str, float | int | None]:
    """Compute pairwise order agreement and Spearman correlation across raters.

    Args:
        ratings: Shape (n_items, n_raters). Higher value = better/more preferred.
    """
    matrix = np.asarray(ratings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("ratings must be 2D with at least 2 raters")

    n_items, n_raters = matrix.shape
    spearmans: list[float] = []
    concordant = 0
    comparable_pairs = 0

    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            rho = _spearman_safe(matrix[:, i], matrix[:, j])
            if rho is not None:
                spearmans.append(rho)
            mask = np.isfinite(matrix[:, i]) & np.isfinite(matrix[:, j])
            values_i = matrix[mask, i]
            values_j = matrix[mask, j]
            for first_idx in range(len(values_i)):
                for second_idx in range(first_idx + 1, len(values_i)):
                    diff_i = values_i[first_idx] - values_i[second_idx]
                    diff_j = values_j[first_idx] - values_j[second_idx]
                    if diff_i == 0.0 and diff_j == 0.0:
                        continue
                    comparable_pairs += 1
                    if diff_i * diff_j > 0.0:
                        concordant += 1

    return {
        "n_items": int(n_items),
        "n_raters": int(n_raters),
        "mean_pairwise_spearman": float(np.mean(spearmans)) if spearmans else None,
        "n_valid_spearman_pairs": len(spearmans),
        "pairwise_order_agreement": (
            float(concordant / comparable_pairs) if comparable_pairs > 0 else None
        ),
        "n_comparable_item_pairs": int(comparable_pairs),
    }


def kendalls_w(ratings: np.ndarray) -> float | None:
    """Compute Kendall's coefficient of concordance W with tie correction.

    Rows with any NaN/inf are dropped so all raters rank the exact same item set.
    """
    matrix = np.asarray(ratings, dtype=np.float64)
    valid_rows = np.all(np.isfinite(matrix), axis=1)
    clean = matrix[valid_rows]
    n_items, m_raters = clean.shape
    if n_items < 2 or m_raters < 2:
        return None

    rank_mat = np.column_stack([_average_ranks(clean[:, j]) for j in range(m_raters)])
    row_sums = rank_mat.sum(axis=1)
    mean_sum = 0.5 * m_raters * (n_items + 1.0)
    s_stat = float(np.sum((row_sums - mean_sum) ** 2))

    tie_corr = 0.0
    for j in range(m_raters):
        _, counts = np.unique(rank_mat[:, j], return_counts=True)
        tie_corr += float(np.sum(counts**3 - counts))

    denom = (m_raters**2) * (n_items**3 - n_items) - m_raters * tie_corr
    if denom <= 0.0:
        return None
    return float(12.0 * s_stat / denom)


def vessel_shared_variance(ratings: np.ndarray) -> dict[str, float | int | None]:
    """Compute leave-one-rater-out shared correlation r_shared and R^2_shared.

    Approximates Vessel et al. (2018) behavior: for each rater, correlate their
    scores with the mean of all OTHER raters over overlapping items. R^2_shared
    is mean(max(0, r_i)^2); residual (1 - R^2_shared) mixes private taste + noise
    when test-retest repeats are unavailable.
    """
    matrix = np.asarray(ratings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("ratings must be 2D with at least 2 raters")

    n_raters = matrix.shape[1]
    r_values: list[float] = []
    for j in range(n_raters):
        others = np.delete(matrix, j, axis=1)
        with np.errstate(invalid="ignore"):
            other_mean = np.nanmean(others, axis=1)
        r_j = _pearson_safe(matrix[:, j], other_mean)
        if r_j is not None:
            r_values.append(r_j)

    if not r_values:
        return {
            "n_raters_evaluated": 0,
            "r_shared_mean": None,
            "r2_shared_mean": None,
            "r2_non_shared_plus_noise": None,
        }

    r_arr = np.asarray(r_values, dtype=np.float64)
    r2_arr = np.maximum(0.0, r_arr) ** 2
    r2_mean = float(np.mean(r2_arr))
    return {
        "n_raters_evaluated": len(r_values),
        "r_shared_mean": float(np.mean(r_arr)),
        "r2_shared_mean": r2_mean,
        "r2_non_shared_plus_noise": float(1.0 - r2_mean),
    }
