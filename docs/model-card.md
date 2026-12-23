---
license: mit
library_name: planish
tags:
  - aesthetic-assessment
  - reward-model
  - pluralistic-alignment
  - ui-design
  - mcp
---

# `codepawl/planish` Model Card (Draft for Phase 1/2 Release)

This repository will host trained valuation heads and calibration artifacts for **`planish`**: factorized **Shared Craft**, **Steerable Taste**, and **Temporal MAYA** scoring for Visual/UI and Text generation.

> **Status (`v0.1.0`, Phase 2A v2 staged)**: `planish_ui_permissive.safetensors` (`3.80 MB`, `K=5` `PlanishUIEnsemble`, Apache-2.0/MIT compatible) is trained and dry-run verified locally on `429/432` rendered pages (`145/150` CB and `150/150` SS valid counterfactuals, strict parent-grouped test `CB=33`, `SS=34`). Held-out metrics: **Craft AUROC `0.982`** (MAE `0.081`), **CB Taste drift `0.045`** vs `0.336` ablation (`p=8.64e-8`), **SS Craft diff `0.041`** vs `0.049` (`p=0.009`), **Disentanglement Ratio `12.74`** vs `3.55`, **Slop `within_aes` AUROC `0.964`** vs RGB-only `0.905`, uncertainty `aes 0.0093` vs `cal 0.0032`, **`0.022 ms/page`** on RTX 3060. Upload to HF Hub awaits owner sign-off.

## Intended Checkpoints

| Artifact | Training Data | License | Notes |
| :--- | :--- | :--- | :--- |
| `planish_ui_permissive.safetensors` | `AesCode-358K` (Apache-2.0) + programmatic DOM counterfactuals + `TASTE` (CC BY 4.0) | Apache-2.0 / MIT compatible | Safe for commercial and open-source agent use. |
| `planish_research_full.safetensors` | Above + `PARA` (non-commercial) + `PRISM` responses (CC-BY-NC-4.0) + `FLICKR-AES` (research-only) | Research-only (NC) | Strictly for academic reproduction and ablation parity. |

## Open Frozen Backbones Used

- Structural UI view (`phi_struct`): `facebook/dinov2-small` on wireframe/grayscale renders + DOM box-tree features.
- Surface UI view (`phi_surf`): `google/siglip-base-patch16-224` on RGB renders + palette moments.
- Text view (Phase 1 upgrade target): replacing Pilot 0.5 `BAAI/bge-small-en-v1.5` (33M) with a stronger open LLM embedding plus prototype-anchored residual SPL.

## Known Limitations (from Pilot 0 / 0.5)

- `Personalized-RewardBench` contains a strong `85.18%` profile-blind consensus shortcut across all 3 splits; always report consensus-orthogonalized residual accuracy alongside raw accuracy.
- `purvanshi/TASTE` has 10 designers with no test-retest repeats, so `1 - R^2_shared` (`0.65` to `0.75`) mixes private taste with intra-rater noise.
- Within-`AesCode-358K` dual-view AUROC (`weighted_0.65 = 0.711`, `geometric_0.65 = 0.816`) was measured on only `2` non-cliché pages out of `40`; larger slices are required before making publication claims.
