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

# `codepawl/planish` Model Card (`v0.2.0`)

This repository hosts two permissive `K=5` `PlanishUIEnsemble` checkpoints for `planish`.
Each checkpoint targets one role so craft invariance and personal taste do not compete inside one 32-dim vector.

## Permissive Checkpoints

| Artifact | Role | Size | License |
| :--- | :--- | :--- | :--- |
| `planish_ui_permissive.safetensors` | Shared Craft, Slop detection, and counterfactual Style/Craft separation (Phase 2A v2) | 3.80 MB | Apache-2.0 / MIT / CC-BY-4.0 compatible |
| `planish_ui_human_taste.safetensors` | Pluralistic 10-designer taste embedding (Phase 2D) | 3.80 MB | Apache-2.0 / MIT / CC-BY-4.0 compatible |

Both checkpoints use the identical `PlanishUIEnsemble` architecture and `safetensors` format.
`PlanishUIScorer` loads `planish_ui_permissive.safetensors` by default and loads `planish_ui_human_taste.safetensors` when present.
In environments without PyTorch, `taste_score_render` falls back to `loupe` deterministic craft scoring.

## Quick Usage

Source code and MCP server: [github.com/codepawl/planish](https://github.com/codepawl/planish).

```python
from pathlib import Path

from planish.hub import (
    DEFAULT_CHECKPOINT_NAME,
    HUMAN_TASTE_CHECKPOINT_NAME,
    resolve_checkpoint,
)
from planish.inference import PlanishUIScorer

resolve_checkpoint(DEFAULT_CHECKPOINT_NAME, allow_download=True)
resolve_checkpoint(HUMAN_TASTE_CHECKPOINT_NAME, allow_download=True)

scorer = PlanishUIScorer()
if scorer.load():
    result = scorer.score_image(Path("desktop-light.png"), html_path=Path("index.html"))
    print(result["craft_pred"], result["slop_prob"], result["human_taste_loaded"])
```

## Measured Results (RTX 3060)

### 1. `planish_ui_permissive.safetensors` (Phase 2A v2)

Training data: `AesCode-358K` (`120` pages), `12` clean calibration templates, and programmatic DOM counterfactuals (`145` craft-break pairs, `150` style-shift pairs).

Held-out test metrics (`CB=33`, `SS=34`):
- Craft AUROC (`V_det >= 0.75`): `0.982` (MAE `0.081`).
- Craft-break taste drift: `0.045` vs `0.336` ablation (Wilcoxon `p = 8.64e-8`).
- Style-shift craft difference: `0.041` vs `0.049` ablation (Wilcoxon `p = 0.009`).
- Disentanglement ratio: `12.74` vs `3.55` ablation.
- Slop AUROC (`within_aes`): `0.964` vs `0.905` for RGB-only SigLIP.
- Uncertainty spread (`aes` vs `cal`): `0.0093` vs `0.0032` (`2.96x`).
- Head-only batched inference latency: `0.022 ms/page` on RTX 3060 (excludes backbone encoding, see table below).

Scaled `lmarena-ai/arena-webdev-preferences` (`293` usable pairs, `112` craft-matched, `test=89` grouped by `session_id`):
- `phase2a_v2_frozen_bt`: `58.43%` overall vs `44.94%` for `craft_only_vdet` (McNemar `p = 0.0054`).
- `raw_siglip_bt` (768-d baseline): `60.67%` overall (`55.88%` craft-matched).

### 2. `planish_ui_human_taste.safetensors` (Phase 2D)

Training data: Phase 2A v2 data plus `lmarena-ai/arena-webdev-preferences` (`204` train pairs) and `purvanshi/TASTE` (`15,240` train pairs, `10` evaluators).
Each head freezes `taste_proj` to a train-only CB-whitened pluralistic basis (`20` dims) plus generalized Fisher `SS/CB` vectors (`12` dims), then trains a compact `taste_refine` residual.

Strict image-disjoint `purvanshi/TASTE` test set (`0%` image overlap, `196` unseen images, `6,570` pairs, `5,400` contested):
- `raw_siglip` (768-d): `54.14%` consensus, `57.40%` `proto` (`56.35%` contested), `57.43%` `bt_probe` (`55.96%` contested).
- `phase2a_v2_frozen` (32-d): `51.55%` consensus, `49.47%` `proto`, `51.42%` `bt_probe`.
- `v04_single_vec_ablation` (32-d): `55.28%` consensus, `55.80%` `proto` (`53.44%` contested), `56.91%` `bt_probe` (`54.69%` contested).
- `planish_ui_human_taste` (32-d): `56.29%` consensus, `59.13%` `proto` (`56.81%` contested), `58.46%` `bt_probe` (`56.06%` contested).
- `planish_ui_human_taste` vs `raw_siglip`: `+1.73%` on `proto` (McNemar `p = 0.0018`) and `+1.03%` on `bt_probe` (McNemar `p = 0.0527`).
- `planish_ui_human_taste` vs single-vector ablation: `+3.33%` on `proto` (McNemar `p = 7.97e-13`) and `+1.55%` on `bt_probe` (McNemar `p = 0.0044`).

Scaled `lmarena-ai/arena-webdev-preferences` (`test=89`):
- `planish_ui_human_taste`: `57.30%` overall vs `44.94%` for `craft_only_vdet` (McNemar `p = 0.0096`).

## Latency & Resource Measurements (RTX 3060)

The `0.022 ms/page` figure measures batched head-only GPU compute. Full scoring includes `DINOv2-Small`, `SigLIP`, and CPU preprocessing.

| Configuration | Head-only batched (`b=64`) | Head-only single (prealloc / eager) | GPU E2E (backbones + both heads) | Full `score_image()` wall (`fp32`) | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Default `SigLIP-Base-224` | `0.022` to `0.043 ms/page` | `1.72 ms` / `1.78 ms` | `17.42 ms` (`fp32`) / `15.04 ms` (`fp16`) | `41.20 ms` | `919.7 MB` (`fp32`) / `503.8 MB` (`fp16`) |
| Experimental `SigLIP-SO400M-384` | `0.030 ms/page` | `1.76 ms` / N/A | `49.24 ms` (`fp16`) | `165.06 ms` | `1,824.4 MB` (`fp16`) |

CPU preprocessing (`make_wireframe_view`, palette moments, and DOM stats) averaged `4.97 ms/page` on the same sample.

## Experimental `SigLIP-SO400M-384` Branch (Phase 8)

We evaluated `google/siglip-so400m-patch14-384` (`1152-d`, `384x384`) on branch `exp/rival-fixes-so400m`.
We also expanded `lmarena-ai/arena-webdev-preferences` to `1,182` usable pairs (`train=829`, `test=353`, `craft_matched=99`, `0` render errors).

| Metric | Default `SigLIP-Base-224` | Exp `SigLIP-SO400M-384` | `LAION v2` / `PickScore v1` |
| :--- | :--- | :--- | :--- |
| `TASTE` `6,570` `proto` (`contested`) | `59.13%` (`56.81%`) | `57.67%` (`55.44%`) | `55.63%` probe / `58.48%` probe |
| `TASTE` `6,570` `bt_probe` (`contested`) | `58.46%` (`56.06%`) | `57.93%` (`55.59%`) | `55.88%` probe / `58.78%` probe |
| `WebDev Arena v2` (`n=353`, `cm=99`) | `60.06%` (`60.61%`) | `63.17%` (`63.64%`) | `57.79%` probe / `60.34%` probe |
| AI Slop AUROC (`aes_vs_clean` / `within_aes`) | `0.9762` / `0.9643` | `0.9921` / `0.9881` | `0.3175` ZS / `0.4286` ZS |
| Phase 2A Craft AUROC / Disentanglement | `0.982` / `12.74` | `0.949` / `8.38` | N/A |

`planish` with `SigLIP-SO400M-384` beat `craft_only_vdet` (`49.01%`, `p = 4.92e-8`) and `PickScore v1` zero-shot (`52.97%`, `p = 0.0078`) on `WebDev v2`.
The gain over default `SigLIP-Base-224` on `WebDev v2` (`+3.12%`) was not statistically significant (`p = 0.320`).
On `TASTE` `proto`, default `SigLIP-Base-224` outperformed `SigLIP-SO400M-384` (`59.13%` vs `57.67%`, `p = 0.036`).
We kept `SigLIP-Base-224` as the default backbone because it is `3.3x` faster on GPU, uses `3.6x` less VRAM, and keeps stronger craft disentanglement.
`PlanishUIScorer` auto-selects `google/siglip-so400m-patch14-384` when callers supply a checkpoint with `surf_dim=1164`.

## Why Two Checkpoints

Ablations across Phase 2C, Phase 2D, and Phase 2E tested forcing both objectives into one 32-dim `L2`-normalized vector:
- Phase 2C (joint random-init SGD): `53.49%` strict `TASTE` `bt_probe`, `6.95` disentanglement ratio.
- Phase 2D (frozen hybrid basis plus `taste_refine`): `59.13%` strict `TASTE` `proto`, `3.71` disentanglement ratio.
- Phase 2E (block-split frozen `[:20]` plus trainable `[20:32]`): `58.26%` on `[:20]` alone, dropping to `56.56%` on full `[:32]`, `5.02` disentanglement ratio.

One shared `L2` sphere creates a cosine floor on craft-break pairs while style variance dilutes human taste.
Shipping two dedicated checkpoints preserves `12.74` disentanglement on the primary head and `59.13%` personal taste accuracy on the human-taste head.

## Open Frozen Backbones

- Structural UI view (`phi_struct`): `facebook/dinov2-small` on wireframe renders plus DOM box-tree statistics.
- Surface UI view (`phi_surf`): `google/siglip-base-patch16-224` on RGB renders plus palette moments.
- Text research branch (Phase 1A): `Qwen/Qwen3-Embedding-0.6B` with prototype-anchored residual scoring.

## Known Limitations & Leakage Audit

- Legacy `purvanshi/TASTE` `prompt_id` splitting leaked `488 / 496` test images (`98.39%`) across dimensions because `644` images form `160` disjoint connected components. All Phase 2C, 2D, and 2E numbers use strict `image_group_id` splits with `0%` image overlap.
- `purvanshi/TASTE` has `10` evaluators with no test-retest repeats, so measured disagreement mixes private taste with intra-rater noise.
- `planish_ui_human_taste.safetensors` covers `3.71` disentanglement on its own. Always use `planish_ui_permissive.safetensors` for craft, slop, and counterfactual invariance checks.
- Research-only datasets (`PARA`, `PRISM`, `FLICKR-AES`) remain strictly excluded from both permissive checkpoints.
