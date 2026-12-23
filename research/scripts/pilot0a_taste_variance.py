"""Pilot 0A: Empirical shared-vs-private designer agreement on purvanshi/TASTE.

Measures per-dimension inter-designer agreement (Kendall's W, pairwise Spearman,
pairwise order agreement, and leave-one-rater-out Vessel R^2_shared) across the
real TASTE graphic design rankings and hallucination annotations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planish.variance import kendalls_w, vessel_shared_variance

DATA_DIR = REPO_ROOT / "planish" / "data" / "taste"
OUT_PATH = REPO_ROOT / "planish" / "results" / "pilot0a_taste_variance.json"


def _compute_prompt_block_stats(group: pd.DataFrame) -> dict[str, object]:
    """Compute agreement metrics across prompt-grouped ranking blocks."""
    block_kendalls: list[float] = []
    block_spearmans: list[float] = []
    block_r_shared: list[float] = []
    block_r2_shared: list[float] = []
    concordant = 0
    comparable = 0
    blocks_used = 0

    for _, prompt_df in group.groupby("prompt_id"):
        # Average duplicate stage rankings if any exist for the same (asset, evaluator).
        pivot = prompt_df.pivot_table(
            index="asset_id",
            columns="evaluator_id",
            values="rank",
            aggfunc="mean",
        )
        # Negate rank so higher score = better preference.
        score_matrix = -pivot.to_numpy(dtype=np.float64)
        if score_matrix.shape[0] < 3 or score_matrix.shape[1] < 2:
            continue

        blocks_used += 1
        kw = kendalls_w(score_matrix)
        if kw is not None:
            block_kendalls.append(kw)

        vessel = vessel_shared_variance(score_matrix)
        if vessel["r_shared_mean"] is not None:
            block_r_shared.append(float(vessel["r_shared_mean"]))
            block_r2_shared.append(float(vessel["r2_shared_mean"]))

        n_items, n_raters = score_matrix.shape
        for i in range(n_raters):
            for j in range(i + 1, n_raters):
                mask = np.isfinite(score_matrix[:, i]) & np.isfinite(score_matrix[:, j])
                if mask.sum() >= 3:
                    col_i = pd.Series(score_matrix[mask, i]).rank().to_numpy()
                    col_j = pd.Series(score_matrix[mask, j]).rank().to_numpy()
                    if np.std(col_i) > 0 and np.std(col_j) > 0:
                        block_spearmans.append(float(np.corrcoef(col_i, col_j)[0, 1]))
                vals_i = score_matrix[mask, i]
                vals_j = score_matrix[mask, j]
                for first_idx in range(len(vals_i)):
                    for second_idx in range(first_idx + 1, len(vals_i)):
                        diff_i = vals_i[first_idx] - vals_i[second_idx]
                        diff_j = vals_j[first_idx] - vals_j[second_idx]
                        if diff_i == 0.0 and diff_j == 0.0:
                            continue
                        comparable += 1
                        if diff_i * diff_j > 0.0:
                            concordant += 1

    r2_mean = float(np.mean(block_r2_shared)) if block_r2_shared else None
    return {
        "n_rows": int(len(group)),
        "n_evaluators": int(group["evaluator_id"].nunique()),
        "n_prompts_used": int(blocks_used),
        "kendalls_w_mean": float(np.mean(block_kendalls)) if block_kendalls else None,
        "kendalls_w_std": float(np.std(block_kendalls)) if block_kendalls else None,
        "mean_pairwise_spearman": float(np.mean(block_spearmans)) if block_spearmans else None,
        "pairwise_order_agreement": float(concordant / comparable) if comparable > 0 else None,
        "n_comparable_pairs": int(comparable),
        "r_shared_mean": float(np.mean(block_r_shared)) if block_r_shared else None,
        "r2_shared_mean": r2_mean,
        "r2_non_shared_plus_noise": float(1.0 - r2_mean) if r2_mean is not None else None,
    }


def _compute_hallucination_agreement(halluc: pd.DataFrame) -> dict[str, object]:
    """Compute ordinal (0/1/2) and binarized (>=1) agreement on hallucination flags."""
    results_by_track: dict[str, object] = {}
    for track_name, track_df in halluc.groupby("track"):
        pivot = track_df.pivot_table(
            index=["prompt_id_src", "asset_id"],
            columns="evaluator_id",
            values="hallucination_value",
            aggfunc="mean",
        )
        matrix = pivot.to_numpy(dtype=np.float64)
        n_items, n_raters = matrix.shape
        exact_3class = 0
        exact_binary = 0
        total_pairs = 0
        any_halluc_rate = float(np.mean(matrix[np.isfinite(matrix)] >= 0.5))
        major_rate = float(np.mean(matrix[np.isfinite(matrix)] >= 1.5))
        cohens_binary: list[float] = []
        spearmans_ord: list[float] = []
        for i in range(n_raters):
            for j in range(i + 1, n_raters):
                mask = np.isfinite(matrix[:, i]) & np.isfinite(matrix[:, j])
                if mask.sum() < 5:
                    continue
                ord_i = np.rint(matrix[mask, i]).astype(int)
                ord_j = np.rint(matrix[mask, j]).astype(int)
                exact_3class += int(np.sum(ord_i == ord_j))
                bin_i = (ord_i >= 1).astype(int)
                bin_j = (ord_j >= 1).astype(int)
                exact_binary += int(np.sum(bin_i == bin_j))
                total_pairs += int(len(ord_i))
                po = float(np.mean(bin_i == bin_j))
                p1 = float(np.mean(bin_i))
                p2 = float(np.mean(bin_j))
                pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
                if pe < 1.0:
                    cohens_binary.append((po - pe) / (1.0 - pe))
                rank_i = pd.Series(matrix[mask, i]).rank().to_numpy()
                rank_j = pd.Series(matrix[mask, j]).rank().to_numpy()
                if np.std(rank_i) > 0 and np.std(rank_j) > 0:
                    spearmans_ord.append(float(np.corrcoef(rank_i, rank_j)[0, 1]))
        results_by_track[str(track_name)] = {
            "n_items": int(n_items),
            "n_raters": int(n_raters),
            "scale": "0=No Hallucination, 1=Minor, 2=Major",
            "any_hallucination_rate": any_halluc_rate,
            "major_hallucination_rate": major_rate,
            "exact_3class_pairwise_agreement": (
                float(exact_3class / total_pairs) if total_pairs > 0 else None
            ),
            "binary_any_pairwise_agreement": (
                float(exact_binary / total_pairs) if total_pairs > 0 else None
            ),
            "binary_any_mean_cohens_kappa": (
                float(np.mean(cohens_binary)) if cohens_binary else None
            ),
            "ordinal_mean_pairwise_spearman": (
                float(np.mean(spearmans_ord)) if spearmans_ord else None
            ),
            "n_rater_pairs": int(len(cohens_binary)),
            "all_raters_unanimous_3class_rate": float(
                np.mean(np.nanstd(matrix, axis=1) == 0.0)
            ),
        }
    return results_by_track


def main() -> None:
    rankings = pd.read_parquet(DATA_DIR / "rankings.parquet")
    evaluators = pd.read_parquet(DATA_DIR / "evaluators.parquet")
    halluc = pd.read_parquet(DATA_DIR / "hallucinations.parquet")

    print("=== Evaluators ===")
    print(evaluators.to_string(index=False))
    print("\n=== Tracks & Dimensions ===")
    print(rankings.groupby(["track", "dimension"]).size().to_string())

    # Map overlap between evaluators to verify within-track vs cross-track cohorts.
    evaluator_tracks = {
        str(row["evaluator_id"]): list(row["tracks"])
        for _, row in evaluators.iterrows()
    }

    by_track_dimension: dict[str, object] = {}
    summary_rows: list[dict[str, object]] = []
    for (track, dimension), group in rankings.groupby(["track", "dimension"]):
        stats = _compute_prompt_block_stats(group)
        key = f"{track}::{dimension}"
        by_track_dimension[key] = stats
        summary_rows.append(
            {
                "track": str(track),
                "dimension": str(dimension),
                **stats,
            }
        )

    # Check whether the exact same (prompt, asset) items ever receive ratings from both tracks.
    overlap_pairs = rankings.groupby(["track", "dimension"])["asset_id"].apply(set).to_dict()
    track_assets = rankings.groupby("track")["asset_id"].apply(set).to_dict()
    tracks = list(track_assets.keys())
    cross_track_asset_overlap = 0
    if len(tracks) >= 2:
        cross_track_asset_overlap = len(track_assets[tracks[0]].intersection(track_assets[tracks[1]]))

    # Aggregate across Craft-leaning vs Taste-leaning dimensions if clearly separated by W.
    halluc_stats = _compute_hallucination_agreement(halluc)

    summary_df = pd.DataFrame(summary_rows).sort_values("kendalls_w_mean", ascending=False)
    print("\n=== Per-(Track, Dimension) Designer Agreement (sorted by Kendall's W) ===")
    cols = [
        "track",
        "dimension",
        "n_evaluators",
        "n_prompts_used",
        "kendalls_w_mean",
        "mean_pairwise_spearman",
        "pairwise_order_agreement",
        "r2_shared_mean",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== Hallucination Flag Agreement ===")
    print(json.dumps(halluc_stats, indent=2))
    print(f"\nCross-track shared asset_ids: {cross_track_asset_overlap}")

    output = {
        "dataset": "purvanshi/TASTE",
        "license": "CC-BY-4.0",
        "n_ranking_rows": int(len(rankings)),
        "n_halluc_rows": int(len(halluc)),
        "n_evaluators": int(len(evaluators)),
        "evaluator_tracks": evaluator_tracks,
        "cross_track_asset_overlap": int(cross_track_asset_overlap),
        "unique_dimensions": sorted(str(dim) for dim in rankings["dimension"].unique()),
        "unique_tracks": sorted(str(t) for t in rankings["track"].unique()),
        "per_track_dimension": by_track_dimension,
        "hallucination_agreement": halluc_stats,
        "caveats": [
            "TASTE has 10 professional designers total partitioned across tracks (no test-retest repeats).",
            "1 - R^2_shared combines genuine private taste with intra-rater noise.",
        ],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
