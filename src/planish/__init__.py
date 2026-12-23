"""planish: Factorized Shared Craft, Steerable Taste, and Temporal MAYA."""

from planish.anti_slop import audit_text_slop, audit_ui_slop
from planish.scoring import (
    craft_matched_swap_weight,
    hard_filter_score,
    maya_utility_additive,
    maya_utility_multiplicative,
    monotonic_lexicographic_score,
)
from planish.ui_features import compute_loupe_vdet, fuse_dual_density
from planish.visual_diff import build_visual_diff_packet, extract_loupe_finding_details

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "audit_text_slop",
    "audit_ui_slop",
    "build_visual_diff_packet",
    "compute_loupe_vdet",
    "craft_matched_swap_weight",
    "extract_loupe_finding_details",
    "fuse_dual_density",
    "hard_filter_score",
    "maya_utility_additive",
    "maya_utility_multiplicative",
    "monotonic_lexicographic_score",
]
