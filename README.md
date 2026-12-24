# planish

Factorized **Shared Craft**, **Steerable Taste**, and **Temporal MAYA** valuation, active UI calibration, and MCP server for AI design agents.

> In metalworking, *planishing* smooths and finishes a surface on the anvil without deforming the underlying structure. `planish` applies the same rule to generative AI: steer visual and stylistic taste freely while keeping deterministic craft intact.

## Why `planish` Exists

Standard aesthetic reward models collapse human preference into a single global scalar score. Empirical aesthetics and our own Pilot 0/0.5 experiments show why that creates generic "AI slop":

1. **Human taste is mostly private, not consensus.** On `purvanshi/TASTE` (`10` designers), `R^2_shared` sits at `0.247` to `0.350`. About `65` to `75%` of variance is personal taste plus noise.
2. **LLM UI generators homogenize and leak craft defects.** Across `40` `AesCode-358K` pages, `100%` used Tailwind and `95%` used gradients. Also `95%` used rounded cards, `90%` used 3-column grids, `87.5%` used indigo or purple, and `42.5%` failed `loupe`.
3. **Raw preference benchmarks hide style shortcuts.** On `Personalized-RewardBench` (`2,830` pairs), a profile-blind linear classifier scores **`85.18%`** from lexical cues alone. Projecting out consensus exposes **`73.18%`** personal signal (`p = 3.38e-22`).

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

- **Layer 1: Shared Craft (`f_craft`)** `[Inherited Tooling]`: deterministic [`loupe`](https://github.com/codepawl/loupe) checks (contrast, overlap, overflow, alignment) separating hard findings from warnings.
- **Layer 2: Steerable Taste (`z_{u,c}`)** `[Inherited + Novel Adaptation]`: unit-sphere user preference vector (`PAL`/`PALATE`/`SPL`). Unit normalization prevents amplitude collapse.
- **Layer 3: Temporal MAYA & Satiation (`U_MAYA`)** `[Novel Hypothesis]`: bounded `[0, 1]` peak around novelty target `kappa_u`. Weighted dual-view density (`phi_struct`, `phi_surf`) and satiation penalize clichés.
- **Monotonic Lexicographic Aggregator** `[Verified Analytically]`: keeps baseline craft outside the multiplicative gate. Secondary utilities clip to `[0, 1]`, guaranteeing `dS / df_craft >= lam0 > 0`.

## Research Results (Pilot 0 through Phase 2E)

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
| Phase 2A v2 (Fixed CSS CF) | `75` clean parents, `429/432` rendered (`145` valid CB, **`150/150`** valid SS), `60/20/20` split (`CB_test=33`, `SS_test=34`), `K=5` `PlanishUIEnsemble` | **Fixed Tailwind card/button specificity + icon font rules (`+contrast-check=0`, `+cramped-spacing=0`).** Val sweep picked direct CF (`orth=0, hsic=0, cb_inv=1.0, ss_craft=2.0`) over weight-orth/HSIC. Held-out test: **Craft AUROC `0.982`** (MAE `0.081`), **CB Taste drift `0.045` vs `0.336` ablation (`7.4x` lower, Wilcoxon `p=8.64e-8`)**, **SS Craft diff `0.041` vs `0.049` (`p=0.009`)**, SS Taste dist **`1.217`** vs `1.371` (`p=0.532`, n.s.), **Disentanglement Ratio `12.74` vs `3.55`**. Supervised Dual-View Slop **`0.964`** `within_aes` (vs RGB-only `0.905`). Unc `aes 0.0093` vs `cal 0.0032` (`2.96x`). Head-only batched latency **`0.022 ms/page`** (`3.80 MB` `.safetensors`). End-to-end GPU latency with both backbones is `17.42 ms` (`fp32`) or `15.04 ms` (`fp16`). |
| Phase 2B (Human Taste Eval) | `arena-webdev-preferences` (`CC-BY-4.0`, `70/71` Vite build **`98.6%`**, `69` rendered, `test=21`, `cm=5`) + `purvanshi/TASTE` (`MIT`, `644/644` imgs, **`21,810`** pairs, legacy `prompt_id` split) | **Honest gate kept Phase 2A v2 active (`promoted=False`).** `planish_v02_joint` lifted `TASTE` consensus from `52.11%` to `62.53%` in 32 dims while keeping Craft (`0.981`) and Slop (`0.964`), **but** one global vector suppressed per-designer spread (`62.45%`, `p=0.795`). Phase 2C audited and replaced the legacy `prompt_id` split after finding `98.39%` image leakage across dimensions. |
| Phase 2C (Scale + Leakage Audit) | `arena-webdev-preferences` (`480` rows, `296/297` Vite build **`99.7%`**, **`293` usable**, **`112` craft-matched**, `test=89`, `cm=34`) + `purvanshi/TASTE` (`160` image components, strict image-disjoint `test=6,570`, `5,400` contested) | Legacy `prompt_id` split leaked **`488/496` test images (`98.39%`)** and **`6,360/6,600` test pairs**. On strict image-disjoint `TASTE` (`0%` overlap), `raw_siglip` dropped from `64.36%` to **`57.40%` `proto` (`56.35%` cont)** and **`57.43%` `bt_probe` (`55.96%` cont)**. On scaled WebDev Arena, `phase2a_v2_frozen_bt` reached **`58.43%`** vs `44.94%` `craft_only` (**`p=0.0054`**). Joint SGD Phase 2C.2 reached `56.13%` `bt_probe` (`6.66` disentanglement). |
| Phase 2D (Frozen Hybrid Basis) | Same strict image-disjoint `TASTE` (`test=6,570`, `5,400` contested) + scaled WebDev (`test=89`) | Frozen train-only CB-whitened pluralistic basis (`20` dims) plus generalized Fisher `SS/CB` vectors (`12` dims) plus `taste_refine` residual (`2,176` params/member). **Beat 768-d `raw_siglip` on 32 dims:** **`59.13%` `proto`** (`56.81%` cont, **`p=0.0018`**) and **`58.46%` `bt_probe`** (`56.06%` cont, `p=0.0527`), beating single-vector ablation (`55.80%`, **`p=7.97e-13`**). Scaled WebDev **`57.30%`** vs `44.94%` `craft_only` (`p=0.0096`). Published as `planish_ui_human_taste.safetensors` (`dis=3.71` alone). |
| Phase 2E (Block-Split Ablation) | Frozen `[:20]` pluralistic + trainable `[20:32]` `CB/SS` in one shared 32-d `L2` sphere | Isolated `[:20]` slice kept **`58.26%` `proto` / `57.66%` `bt_probe`**, while full `[:32]` dropped to `56.56%` / `56.26%` and `dis=5.02` (`cb=0.127`). Confirmed the Pareto floor of one shared 32-d `L2` sphere and motivated shipping two dedicated checkpoints. |
| Phase 4C (DOM + Anti-Slop) | 4 live `M_canon` rebuilds (`gemini-4-helium`, Google Fonts unlocked, DOM CSS + `anti_slop.py`) | vs blind `N=4`: `loupe` pass **`0.50 -> 0.75`**, `V_det` **`0.761 -> 0.914`**, findings **`3.50 -> 1.00`**, `ui_slop` **`1.000 -> 0.000`**, eyebrows **`2.25 -> 0.00`**, chips **`10.00 -> 0.00`**, words **`396 -> 152`**, raw `SigLIP+DINOv2` **`0.640 -> 0.659`**. Honest blind human vote tied (`2W-2L`, `p=1.0`; `8/8` Left across 4B+4C). |
| Phase 5A + 5C (`v0.3.0` Visual-Diff + Craft-Repair) | Closed 2-step loop: `vlm_ref_visual` followed by up to 2 surgical `loupe` craft-repair passes | `vlm_ref_visual` jumped raw `SigLIP+DINOv2` **`0.659 -> 0.819`** (`teenage_engineering +0.314`, `rauno +0.250`, `palette_l1 0.119 -> 0.087`). Craft-repair closed `rauno` (`6 -> 0` findings, `V_det 0.560 -> 0.961`) and `stripe` (`3 -> 0`, `0.787 -> 1.000`): final **`4/4` pass (`100%`), `0.00` findings, `V_det 0.990`, `raw_avg 0.817`, `ui_slop 0.025`, `138.8` words**. |
| Phase 6A + 6B (`v0.4.0` CDP Blueprint + CIEDE2000 + Motion Parity) | Live CDP extraction (`extract_cdp_blueprint.mjs`, wide-gamut OKLCH/display-p3, section bands, CSS effects, hover diffs, transitions, keyframes) + `Delta-E2000` / `effect_motion_parity` loop vs Phase 5C | `palette_l1` **`0.0878 -> 0.0223` (`-74.6%`)**, `recall Delta-E2000` **`4.72 -> 2.29` (`-51.5%`)**, `symmetric Delta-E2000` **`3.51 -> 2.04`**, `effect_motion_parity` **`0.576 -> 0.963`**, **`4/4` `100%` `loupe` pass / `0.00` findings**. `raw_avg` `0.817 -> 0.755` (`teenage_engineering` `0.848 -> 0.599` from original layout while keeping `Delta-E2000=0.98`, `parity=0.98`). Blind single-rater vote: **`3W-1L`** (won `linear`, `teenage_engineering`, `stripe`, lost `rauno`; note `12/12` Left bias across 4B/4C/6AB). |
| Phase 7 (`v0.5.0` Temporal Motion & Clean-Room WebGL2/3D Verifier) | `motion_fidelity.py`, `audit-motion`, clean-room WebGL2/3D sniffer + MP4 capture (`3` showcase tracks: `stripe_webgl2`, `klangwerk_3d`, `Planar` 2-way dial steering) | `stripe_webgl2`: `webgl2`, `2` shaders, `0` errors, **`7/8`** primitives (`parity 0.894`), `canvas_is_alive=True` (`23.4%` active px), `loupe 1.00 / 0 findings`, `ui_slop 0.0`, `raw_avg 0.7375`. `klangwerk_3d`: `3d_projection_matrix` + Phong/Fresnel, `0` errors, `loupe 1.00 / 0 findings` (OLED animated in idle). `Planar` dial steering: `symmetric Delta-E2000 = 7.18` (`warm_editorial` `0` findings vs `stark_tech` `5` spacing warnings). |
| Phase 8 (`SigLIP-SO400M-384` Branch, Scaled `WebDev v2`, CDP Fixes) | `exp/rival-fixes-so400m`: uncapped `@keyframes` + `accent_palette` (`4` live sites), `WebDev Arena v2` (`1,182` usable pairs, `test=353`, `cm=99`), strict `TASTE` (`6,570` pairs), RTX 3060 E2E timing | CDP extractor hit `8/8` signature colors below `Delta-E2000 2.0` (`#635bff` `0.0`) and `85/85` unique `linear.app` keyframes in `4.62s` mean time. On `WebDev v2`, `planish-so400m` hit `63.17%` (`63.64%` craft-matched, `p=4.92e-8` vs craft) vs `60.06%` default `SigLIP-Base` (`p=0.320`). On `TASTE`, default `SigLIP-Base` beat `SO400M` (`59.13%` vs `57.67%`, `p=0.036`). `SO400M` raised Slop AUROC to `0.9921 / 0.9881`, but dropped Craft AUROC (`0.949`) and Disentanglement (`8.38`) at `3.3x` GPU latency. Keep `SigLIP-Base-224` as default. |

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

# Audit HTML UI or plain LLM text for slop (v0.3.0+; --allow-reference-effects in v0.4.0)
planish audit-slop path/to/page.html --mode ui --max-words 320
planish audit-slop path/to/page.html --allow-reference-effects
planish audit-slop "Seamlessly elevate your workflow." --mode text

# Measure area-weighted CIEDE2000 color gap and optional CDP effect/motion parity (v0.4.0)
planish audit-color ref.png draft.png --ref-bp ref_bp.json --cand-bp cand_bp.json

# Verify multi-frame motion liveness, hover visibility, and clean-room WebGL/3D parity (v0.5.0)
planish audit-motion --frames t0.png t1.png t2.png --ref-bp ref_bp.json --cand-bp cand_bp.json

# Render via loupe and emit a visual-diff + craft-repair packet (v0.3.0)
planish critique-diff path/to/page.html --workspace demo --ref-png ref.png --save-proof-dir out/proof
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

- Model repo: [`codepawl/planish`](https://huggingface.co/codepawl/planish) (override via `PLANISH_HF_REPO`).
- **Published checkpoints (`v0.2.0`, Apache-2.0 / MIT / CC-BY-4.0 compatible):**
  - `planish_ui_permissive.safetensors` (`3.80 MB`, Phase 2A v2): Shared Craft (`0.982` AUROC), Slop (`0.964` `within_aes`), Disentanglement (`12.74`), `WebDev v1` (`58.43%`, `p=0.0054` vs `craft_only`), `WebDev v2` (`49.01%` alone on `n=353`).
  - `planish_ui_human_taste.safetensors` (`3.80 MB`, Phase 2D): Pluralistic 10-designer taste (`59.13%` `proto` / `58.46%` `bt_probe` on strict image-disjoint `TASTE`, beating 768-d `raw_siglip` `57.40%` at `p=0.0018`), `WebDev v2` (`60.06%`, `60.61%` craft-matched on `n=353`).
- **Latency on RTX 3060 (`planish v0.5`, `DINOv2-Small` + `SigLIP-Base-224` + both heads):**
  - Head-only batched (`b=64`): `0.022` to `0.043 ms/page`. Head-only single-call: `1.72 ms` pre-allocated or `1.78 ms` eager.
  - End-to-end GPU (`DINOv2-Small` + `SigLIP-Base-224` + both heads): `17.42 ms` (`fp32`, `919.7 MB` VRAM) or `15.04 ms` (`fp16`, `503.8 MB` VRAM).
  - Full `PlanishUIScorer.score_image()` wall clock (`fp32`, disk read + CPU features + processors + GPU): `41.20 ms/page`.
- `PlanishUIScorer` loads both checkpoints automatically when present (`resolve_siglip_backbone` also supports optional `SigLIP-SO400M-384` checkpoints with `surf_dim=1164`). Without PyTorch, it falls back to `loupe` craft scoring (`PLANISH_DISABLE_NEURAL=1`).
- Use `PLANISH_CHECKPOINT` and `PLANISH_HUMAN_TASTE_CHECKPOINT` to override local paths.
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

Code, calibration templates, and permissive documentation are MIT licensed ([`LICENSE`](./LICENSE)). Upstream research datasets keep their own licenses. See [`docs/model-card.md`](./docs/model-card.md) for commercial vs research-only boundaries.
