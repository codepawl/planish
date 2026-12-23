# planish

Factorized **Shared Craft**, **Steerable Taste**, and **Temporal MAYA** valuation, active UI calibration, and MCP server for AI design agents.

> In metalworking, *planishing* smooths and finishes a surface on the anvil without deforming the underlying structure. `planish` applies the same rule to generative AI: steer visual and stylistic taste freely while keeping deterministic craft intact.

## Why `planish` Exists

Standard aesthetic reward models collapse human preference into a single global scalar score. Empirical aesthetics and our own Pilot 0/0.5 experiments show why that creates generic "AI slop":

1. **Human taste is mostly private, not consensus.** On real professional graphic design rankings (`purvanshi/TASTE`, 10 designers), leave-one-rater-out shared variance `R^2_shared` sits at only **`0.247` to `0.350`**. Roughly 65-75% of rating variance is individual taste plus rater noise.
2. **Current LLM UI generators homogenize heavily and leak craft defects.** Across 40 sequential real HTML pages from `SamuelBang/AesCode-358K`, **`100%`** used Tailwind, **`95%`** used gradients and rounded cards/pills, **`90%`** used 3-column grids, **`87.5%`** used indigo/purple/violet hues, and **`42.5%`** failed deterministic `loupe` craft checks (contrast, tiny targets, unlabeled inputs).
3. **Raw preference benchmarks hide style shortcuts.** Across all 3 splits of `Personalized-RewardBench` (2,830 pairs), a **profile-blind** linear classifier scores **`85.18%`** from lexical cues alone (`"your interest"` ~3.2x in rejected, `"however"` ~2.2x in chosen). Projecting out the consensus direction exposes genuine personal signal underneath (**`73.18%`**, `p = 3.38e-22`).

## Architecture

```text
User / Agent Harness (e.g. batten, MCP client)
  │
  ├── 1. taste_next_pair(workspace_id, context)      # Active uncertainty A/B pick (craft-matched)
  ├── 2. taste_record_choice(workspace_id, ...)      # Bayesian update of workspace taste vector z_{u,c}
  ├── 3. taste_export_brief(workspace_id, dials)     # OKLCH tokens + low-sat exemplars + anti-slop list
  └── 4. taste_score_render(workspace_id, html/url)  # Deterministic loupe V_det + 3-channel critique
```

Every scoring component in `research/ROADMAP.md` is explicitly tagged as `[Inherited]` (established literature) or `[Novel Hypothesis]` (ablation-required):

- **Layer 1: Shared Craft (`f_craft`)** `[Inherited Tooling]`: deterministic Chromium detectors from [`loupe`](https://github.com/codepawl/loupe) (WCAG contrast, overlap, overflow, sibling alignment) separating hard `findings` from capped advisory `warnings`.
- **Layer 2: Steerable Taste (`z_{u,c}`)** `[Inherited + Novel Adaptation]`: context + cohort + user preference vector (`PAL`/`PALATE`/`SPL`), regularized on the unit sphere to avoid Euclidean amplitude collapse.
- **Layer 3: Temporal MAYA & Satiation (`U_MAYA`)** `[Novel Hypothesis]`: bounded `[0, 1]` peak around user novelty target `kappa_u`, penalized by weighted dual-view density (`phi_struct`: wireframe DINOv2 + DOM stats, `phi_surf`: SigLIP + palette moments) and user session satiation.
- **Monotonic Lexicographic Aggregator** `[Verified Analytically]`: keeps baseline craft outside the multiplicative gate and clips secondary utilities into `[0, 1]`, guaranteeing `dS / df_craft >= lam0 > 0` everywhere (eliminating sign-inversion bugs).

## Pilot 0 & Pilot 0.5 Results (Positive and Negative)

Full JSON outputs live in [`research/results/`](./research/results) and the append-only decision trail lives in [`research/decisions.tsv`](./research/decisions.tsv).

| Pilot | Dataset / Fixture | Key Verified Result |
| :--- | :--- | :--- |
| Pilot 0A | `purvanshi/TASTE` (10 pro designers, CC BY 4.0) | `R^2_shared` = `0.247` (`color_harmony`) to `0.350` (`descriptions::typography`). Craft-leaning `descriptions::typography` `W=0.413` vs `aesthetics::color_harmony` `W=0.299`. |
| Pilot 0.5A (PRB) | `Personalized-RewardBench` (all 3 splits, 2,830 pairs) | Profile-blind consensus shortcut hits **`85.18%`** pooled (`Art` `84.5%`, `Lifestyle` `86.6%`, `Society` `83.3%`). After projecting out `w_cons`, zero-bias profile probe reaches **`73.18%`** (`p = 3.38e-22`). |
| Pilot 0.5A/C (PRISM) | `PRISM` (`16,434` pairs, `1,388` users, `209` unseen test) | On `craft_matched_contested` pairs, global consensus drops to `51.69%`, while `consensus_plus_prototype` rises to `54.09%` (`60.16%` overall). Unit-sphere SPL cured amplitude collapse (`std 0.0023 -> 0.122`), but with `bge-small` (33M) still trails `consensus_plus_prototype` (`58.71%` vs `60.16%`, `p = 0.111`). |
| Pilot 0C | 20 synthetic UI pages + `loupe` + DINOv2 / SigLIP | Wireframe DINOv2 slop AUROC **`1.000`** vs RGB SigLIP **`0.306`**. Raw `d_novel` favored garish outliers (`0.537` vs `0.336`); `U_MAYA` multiplicative suppressed them (`0.225` vs `0.538`). `0` monotonic inversions vs `24` buggy unclipped gate. |
| Pilot 0.5B/C (Real UI) | `AesCode-358K` (`40` real pages) + `6` curated distinct | Tailwind `100%`, gradient `95%`, 3-col grid `90%`, indigo/purple `87.5%`. Separated `loupe` pass rate: **`57.5%`** (`23/40`) on `AesCode` vs **`66.7%`** (`4/6`) on `curated`. `weighted_0.65` dual-view fusion hits **`0.992`** (`within_aes` **`0.711`** vs `max()` `0.263`); `geometric_0.65` hits **`0.816`** `within_aes`. |
| Phase 1A (Text Upgrade) | `Qwen/Qwen3-Embedding-0.6B` (left-pad last-token) on `PRB` (`2,830`) + `PRISM` (`16,434`) | `PRB` profile-blind shortcut rose to **`87.5%`** pooled (`Art` `89.7%`, `Life` `88.6%`, `Soc` `88.3%`); `orth_probe` held **`69.6%`** (`p=3.38e-16`), `oracle` **`94.1%`**. On `PRISM`, **`residual_spl_craft_matched`** beat `consensus_plus_prototype` and `bge-small` (**`61.53%`** overall, **`54.56%`** contested, `offdiag_cos=0.021`, `flip=1.000`; `p=0.92` vs blend -> frozen embeddings approaching ceiling). |
| Phase 1B (UI Head K=5) | `AesCode-358K` (`120` real pages) + `12` clean + `36` CF DOM clones (`165/168` rendered) | `AesCode` pass rate **`52.5%`**, cliché **`108/120` (`90.0%`)**. Dual-view `weighted_0.80` **`0.988`** (`within_aes` **`0.557`** vs `max()` `0.287`). `full_orth_cf` improved Craft MAE (`0.1357`), AUROC (`0.7637`), style-shift Craft diff (`0.0054`), OOD unc (`0.0107` vs `0.0038`), **but** over-regularized Taste dist (`0.310`). |
| Phase 2A v2 (Fixed CSS CF) | `75` clean parents, `429/432` rendered (`145` valid CB, **`150/150`** valid SS), `60/20/20` split (`CB_test=33`, `SS_test=34`), `K=5` `PlanishUIEnsemble` | **Fixed Tailwind card/button specificity + icon font rules (`+contrast-check=0`, `+cramped-spacing=0`).** Val sweep picked direct CF (`orth=0, hsic=0, cb_inv=1.0, ss_craft=2.0`) over weight-orth/HSIC. Held-out test: **Craft AUROC `0.982`** (MAE `0.081`), **CB Taste drift `0.045` vs `0.336` ablation (`7.4x` lower, Wilcoxon `p=8.64e-8`)**, **SS Craft diff `0.041` vs `0.049` (`p=0.009`)**, SS Taste dist **`1.217`** vs `1.371` (`p=0.532`, n.s.), **Disentanglement Ratio `12.74` vs `3.55`**. Supervised Dual-View Slop **`0.964`** `within_aes` (vs RGB-only `0.905`). Unc `aes 0.0093` vs `cal 0.0032` (`2.96x`). Latency **`0.022 ms/page`** (`3.80 MB` `.safetensors`, active local checkpoint). |
| Phase 2B (Human Taste Eval) | `arena-webdev-preferences` (`CC-BY-4.0`, `70/71` Vite build **`98.6%`**, `69` rendered, `test=21`, `cm=5`) + `purvanshi/TASTE` (`MIT`, `644/644` imgs, **`21,810`** pairs, **`6,600`** unseen test, **`5,450`** contested) | **Honest gate kept Phase 2A v2 active (`promoted=False`).** On `TASTE`, **`raw_siglip` per-designer `z_u` hit `64.36%` vs `62.41%` consensus (`p=0.00067`), contested `61.49%` vs `58.61%` (`p=8.95e-6`).** `planish_v02_joint` lifted `TASTE` consensus from `52.11%` (Phase 2A v2 frozen) to **`62.53%`** in just 32 dims while preserving Craft (`0.981`) and Slop (`0.964`), **but** a single global `taste_pref_vec` collapsed private per-designer spread (`62.45%`, `p=0.795`). On `webdev` (`test=21`, underpowered): `phase2a_v2_frozen_bt` `57.14%` (`cm 60%`), `joint` `47.62%` (`cm 60%`), `craft_only` `40.48%`, `raw_siglip` `38.10%` (`p>=0.125`). Runtime `PlanishUIScorer` is wired into `taste_score_render` with graceful zero-PyTorch fallback (`17/17` tests pass). |

## Quickstart

Requires Python 3.11+. Core package, calibration catalog, and stdio MCP server depend only on `numpy` and `pillow` (zero PyTorch needed for calibration).

```bash
git clone https://github.com/codepawl/planish.git
cd planish

# Check environment, calibration catalog, loupe, and HF status
PYTHONPATH=src uv run --no-project --with numpy --with pillow python -m planish.cli doctor

# Run unit tests (scoring math, calibration store, MCP stdio round-trip)
uv run --no-project --with pytest --with numpy --with pillow pytest tests -v

# Start the stdio MCP server (for batten or any MCP client)
PYTHONPATH=src uv run --no-project --with numpy --with pillow python mcp/server.py
```

Or install in editable mode:

```bash
pip install -e .
planish doctor
planish mcp
```

For GPU research and training scripts (`torch`, `transformers`, `huggingface-hub`):

```bash
pip install -e ".[ml,dev]"
```

## Hugging Face Models

- Target model repo: [`codepawl/planish`](https://huggingface.co/codepawl/planish) (configured via `PLANISH_HF_REPO`).
- **Current status (`v0.1.0`)**: Phase 2A v2 produced a clean permissive `K=5` UI checkpoint (`data/artifacts/planish_ui_permissive.safetensors`, `3.80 MB`, `145/150` CB and `150/150` SS valid counterfactuals, Craft AUROC `0.982`, Disentanglement Ratio `12.74`), staged locally and dry-run verified while awaiting owner sign-off before uploading to HF Hub. `planish.hub.resolve_checkpoint()` checks local cache / HF Hub cleanly and falls back to the 12-template craft-verified calibration catalog + open HF backbones (`facebook/dinov2-small`, `google/siglip-base-patch16-224`, `Qwen/Qwen3-Embedding-0.6B`).
- Model card and licensing separation: [`docs/model-card.md`](./docs/model-card.md) and [`scripts/publish_hf.py`](./scripts/publish_hf.py).

## Integrations & Docs

- **MCP server setup**: [`mcp/README.md`](./mcp/README.md)
- **Locked 4-tool JSON contract**: [`docs/mcp-contract.md`](./docs/mcp-contract.md)
- **`batten` harness integration guide (`frontend-taste.toml`)**: [`docs/batten-integration.md`](./docs/batten-integration.md)
- **Research roadmap & equation provenance**: [`research/ROADMAP.md`](./research/ROADMAP.md)
- **Literature index**: [`research/literature/README.md`](./research/literature/README.md)

## Repository Layout

```text
planish/
├── src/planish/           # Core Python package (scoring, variance, ui_features, calibration, hub, cli, mcp)
├── mcp/                   # Runnable stdio MCP entry point and client setup guide
├── fixtures/calibration/  # 12 distinct loupe-verified HTML templates + catalog.json
├── docs/                  # MCP contract, batten integration guide, HF model card
├── scripts/               # Fixture builder and Hugging Face upload helper
├── tests/                 # Unit tests for scoring, calibration, and MCP stdio protocol
└── research/              # ROADMAP.md, decisions.tsv, literature index, Pilot 0/0.5 scripts & JSONs
```

## License

Code, calibration templates, and permissive documentation are MIT licensed ([`LICENSE`](./LICENSE)). Upstream research datasets keep their own licenses; see [`docs/model-card.md`](./docs/model-card.md) for commercial vs research-only boundaries.
