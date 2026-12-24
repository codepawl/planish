"""planish: Factorized Shared Craft, Steerable Taste, and Temporal MAYA."""

from planish.anti_slop import audit_text_slop, audit_ui_slop
from planish.color_fidelity import (
    compute_effect_motion_parity,
    compute_palette_delta_e,
    delta_e_2000,
    extract_dominant_palette_from_png,
    parse_css_color_to_srgb,
)
from planish.motion_fidelity import (
    compute_shader_technique_parity,
    compute_temporal_motion_metrics,
)
from planish.scoring import (
    craft_matched_swap_weight,
    hard_filter_score,
    maya_utility_additive,
    maya_utility_multiplicative,
    monotonic_lexicographic_score,
)
from planish.ui_features import compute_loupe_vdet, fuse_dual_density
from planish.visual_diff import build_visual_diff_packet, extract_loupe_finding_details

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "audit_text_slop",
    "audit_ui_slop",
    "build_visual_diff_packet",
    "compute_effect_motion_parity",
    "compute_loupe_vdet",
    "compute_palette_delta_e",
    "compute_shader_technique_parity",
    "compute_temporal_motion_metrics",
    "craft_matched_swap_weight",
    "delta_e_2000",
    "extract_dominant_palette_from_png",
    "extract_loupe_finding_details",
    "fuse_dual_density",
    "hard_filter_score",
    "maya_utility_additive",
    "maya_utility_multiplicative",
    "monotonic_lexicographic_score",
    "parse_css_color_to_srgb",
]
