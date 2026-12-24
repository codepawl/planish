# Planish Roadmap & Architecture Specification

## 1. System Scope & Seam

- **v1 (Ships on RTX 3060 12 GB)**: Factorized Taste Valuation, Grounded Critique, and Inference-Time Controller over any frozen base generator (Visual/UI + Text):
  - Diversity-seeded Best-of-N (`N = 4..8`, seeded with low-saturation exemplars from `M_canon \ M_sat`).
  - Up to 2 bounded Grounded Critique-Refine rounds (never generic "make it prettier" prompts).
  - Reuses `loupe` directly as the deterministic UI craft verifier (`V_det`), preference bank (`loupe taste`), and blind A/B review harness (`buildVariantReviewHtml` / `review.html`).
- **v2 Distillation Seam (Deferred)**:
  - **Trigger**: v1 achieves >= +8 to +10% per-user preference win-rate AND >= 1.5x Vendi diversity over consensus Best-of-N while maintaining >= 98% deterministic craft pass-rate.
  - **Mechanism**: Distill into an open-weight generator via `OPLoRA` (AAAI 2026, locking top-k craft singular subspaces) and/or `SKOP` (`arXiv:2605.06342`, key-orthogonal inference steering).

## 2. Equation Provenance Matrix

Every component below separates established literature (`[Inherited]`) from unvalidated hypotheses proposed for `planish` (`[Novel Hypothesis]`). All novel pieces must beat simpler baselines in ablation before staying in the paper.

### Layer 0: Multi-Granularity Perceptual Encoding

- **Visual/UI Structural View `phi_struct(x)`** `[Novel Hypothesis]`: DOM bounding-box graph statistics (grid entropy, whitespace ratio, typography hierarchy, sibling alignment) + DINOv2 patch embeddings over grayscale wireframe/blurred renders. Target failure mode: whole-image embeddings miss identical SaaS template skeletons when hero images or copy change.
- **Visual/UI Surface View `phi_surf(x)`** `[Inherited + Adaptation]`: OKLCH palette moments (lightness spread, chroma, hue concentration) + font/weight cues + SigLIP embeddings.
- **Text View `phi_text(x)`** `[Inherited]`: Frozen LLM / sentence-encoder embeddings (`BAAI/bge-small-en-v1.5` in Pilot 0B; larger Qwen embeddings in Phase 1).

### Layer 1: Shared Craft `f_craft(x, c)`

`f_craft(x, c) = alpha_det * V_det(x, c) + (1 - alpha_det) * h_craft(phi(x), c)` in `[0, 1]`

- **UI `V_det`** `[Inherited Tooling]`: Deterministic Chromium detectors from `loupe` (WCAG contrast, overlap, `sibling-size-mismatch`, `asymmetric-sibling-alignment`, horizontal overflow, renderability).
- **Text Craft Anchor** `[Adaptation]`: No `loupe` equivalent exists for prose; rely on factuality, instruction compliance, and coherence checks (in `Personalized-RewardBench`, pairs are already craft-matched).

### Layer 2: Context-Conditioned Hierarchical SPL Taste Encoder

`z_{u,c} = z_context(c) + delta_z_cohort(e_u, c) + delta_z_user(u | D_u)`

- **Hierarchical decomposition** `[Inherited]`: Follows `PAL` (`arXiv:2406.08469`) and `PALATE` (`arXiv:2608.18622`).
- **Context term `z_context(c)`** `[Inherited Motivation]`: Grounded in `AesCanvas` / `ContextCanvas` (Aug 2026) showing aesthetic models fail contextual suitability.
- **Swap-guided Preference Learning (SPL) mirroring** `[Inherited]`: `arXiv:2603.12595` (ICLR 2026) solves VPL posterior collapse by pairing `D_u` with swapped `D_u_swap`.
- **Craft-filtered swap weight** `[Novel Hypothesis]`:
  `w_i^cm = exp(-alpha_cm * |f_craft(x_i^+) - f_craft(x_i^-)|)`
  `L_swap^cm = mean(w^cm) * (||mu(D_u) + mu(D_u_swap)||^2 + ||logvar(D_u) - logvar(D_u_swap)||^2)`
  Inputs to `q_psi` are restricted to taste-subspace deltas `delta_g_t = g_t(x^+) - g_t(x^-)`. Risk to ablate: high `alpha_cm` could shrink effective batch size and weaken SPL anti-collapse.
- **Orthogonality + Counterfactual Loss** `[Inherited + Novel Adaptation]`:
  `L = L_BT_craft + L_BT_user + lam_swap * L_swap^cm + lam_orth * ||W_c^T W_t||_F^2 + lam_HSIC * HSIC(h_c, g_t) + lam_cf * L_cf`
  Counterfactual DOM pairs: (a) craft-break / style-keep (`f_craft` drops, `g_t` invariant), (b) style-shift / craft-keep (`f_craft` invariant, `g_t` separates).

### Layer 3: Dual-Manifold Temporal MAYA & User Satiation

- **Theoretical origin** `[Inherited Theory]`: Berlyne (1971) inverted-U arousal, Hekkert MAYA (*Most Advanced, Yet Acceptable*), Zajonc/recommender satiation. No standard closed-form equation exists in VLM/LLM embedding space.
- **Multiplicative 4-factor MAYA utility** `[Novel Hypothesis]`:
  `U_MAYA(x | u, c, t) = exp(-(d_novel(x, c) - kappa_u)^2 / (2 * sigma_M^2)) * max(0, 1 - eta1 * rho_t(x)) * max(0, 1 - eta2 * rho_dot(x)) * max(0, 1 - eta3 * rho_u(x))`
  where `rho_t(x) = max(rho_t_struct(x), rho_t_surf(x))` uses quantile-normalized vMF/kNN density over sliding-window trends and AI-slop index, `rho_dot` is positive density velocity, and `rho_u` is exponentially decayed user/session repetition memory.
- **Additive ablation alternative** `[Baseline]`:
  `U_MAYA_add = clip(novelty_peak - w_sat * rho_t - w_vel * rho_dot - w_user * rho_u, 0, 1)`
- **Key risk tested in Pilot 0C**: In high-dimensional embeddings, `d_novel` can confuse garish outliers with creative originality, and multiplying three `(1 - eta * rho)_+` factors can crush ranking resolution toward 0.

### Aggregator: Monotonic Lexicographic Score & Goodhart Defense

`S(x | u, c, t) = [lam0 * f_c - gamma * max(0, tau_c - f_c)] + G_craft(f_c, tau_c) * [lam1 * U_taste + lam2 * U_MAYA] - beta_unc * sigma_ens(x)`

where `G_craft = sigmoid((f_c - tau_c) / beta)` and `U_taste, U_MAYA in [0, 1]`.

- **Monotonicity proof** `[Verified Analytically]`: Because `G_craft'(f_c) > 0` and `lam1 * U_taste + lam2 * U_MAYA >= 0`, `dS/df_c >= lam0 > 0` everywhere. This eliminates the sign-inversion bug present when negative utilities enter a multiplicative gate.
- **SLOP calibration & LCB penalty** `[Inherited]`: `sigma_ens` is a 5-head ensemble disagreement penalty (pessimistic LCB); mixing weights and reranking temperature are calibrated on a held-out gold set via Sharpened Logarithmic Opinion Pooling (`SLOP`, `arXiv:2605.13537`, May 2026).
- **Hard-filter ablation baseline** `[Baseline]`: Reject any candidate with `f_c < tau_c`; rank passing candidates strictly by `lam1 * U_taste + lam2 * U_MAYA`. Pilot 0C and Phase 1 check whether smooth sigmoid gating actually beats this simpler rule.

### Grounded Critique-Refine & 3-Tier Elicitation

1. **Craft Repair Channel**: Exact `loupe` selector/contrast/alignment/overflow diffs.
2. **Taste Alignment Channel**: Top interpretable deltas `z_{u,c} - g_t(x)` paired with 1 to 2 low-saturation positive exemplars (`rho_t < 0.3`) from `M_canon(c)`.
3. **Anti-Slop Repulsion Channel**: Identifies layout vs surface collision and supplies nearest `M_AI-slop` neighbor as negative contrast.
4. **Elicitation Tiers**: (1) Cold-start interpretable axes + `kappa_u`, (2) k-shot moodboard / `loupe taste` JSONL bank, (3) active craft-matched A/B inside `loupe` `review.html` when posterior uncertainty is high.

## 3. Execution Phases

| Phase | Goal | Compute | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Pilot 0** | Validate core assumptions (`TASTE` variance, text probe, UI `loupe` + dual-view slop/MAYA) | RTX 3060, < 15 min | All 3 JSON reports + honest `decisions.tsv` log; revise any falsified formula |
| **Phase 1** | Build full UI counterfactual generator (`AesCode-358K`), timestamped `M_canon`/`M_sat` plan, full `PARA` + `PRISM` + `PRB` splits | RTX 3060 + disk staging | Clean license-separated splits + verified dataloaders |
| **Phase 2** | Train dual-view Craft/Taste factorized heads + SPL encoder + `K=5` ensemble + SLOP calibration | RTX 3060 (prefix/feature cached) | Full ablation table vs hard-filter, linear additive, unprojected steering, raw SPL |
| **Phase 3** | Grounded Critique-Refine eval (`DesignTaste`, `ContextCanvas`, `TASTE`, `PRB`, `PARA`) + blind McNemar human A/B (`loupe` `review.html`) | RTX 3060 + API/local generator | Paired McNemar `p < 0.05` & Vessel `R^2_shared` / `R^2_private` report |
| **Phase 4 (v2)** | Optional `OPLoRA` / `SKOP` native generator distillation | Paid GPU only if triggered | Triggered only if v1 clears >= +8-10% win-rate and >= 1.5x Vendi diversity |

## 4. Planned Ablation Table

| Ablation Axis | Proposed | Simpler Alternative / Control |
| :--- | :--- | :--- |
| Gate form | `monotonic_lexicographic_score` | `hard_filter_score`, linear additive, buggy unclipped gate |
| MAYA form | `maya_utility_multiplicative` | `maya_utility_additive`, novelty-only (no satiation), no MAYA |
| Slop detector view | Dual-view `max(rho_struct, rho_surf)` | Whole-image RGB (`SigLIP`) only |
| SPL loss | Craft-filtered `L_swap^cm` on `delta_g_t` | Raw SPL swap-mirroring, standard BT without swap |
| Disentanglement | `W_c^T W_t` + HSIC + counterfactual DOM pairs | No orthogonality constraint |
| Uncertainty defense | Ensemble LCB + `SLOP` calibration | Uncalibrated point estimate |
| Elicitation / Feedback | Grounded 3-channel critique-refine | Generic "make it prettier" VLM prompt, naive trend-RAG |

## 5. Pilot 0.5 Empirical Revisions (Must Apply in Phase 1)

Four concrete adjustments triggered by real data in Pilot 0.5A and 0.5B:

1. **Always Evaluate Personalization Against Orthogonalized Residuals & Contested Strata**: Raw `Personalized-RewardBench` accuracy hides an `85.18%` profile-blind consensus shortcut across all 3 splits (`"your interest"` ~3.2x in `rejected`, `"however"` ~2.2x in `chosen`). Projecting out `w_cons` exposed strong real personal signal (`73.18%` pooled, `p = 3.38e-22`). Similarly on `PRISM`, global consensus drops to `51.69%` on `craft_matched_contested` pairs, where adding personal signal lifts accuracy (`+2.40%`). Phase 1 must report both raw and consensus-orthogonalized / contested-stratum accuracy.
2. **Enforce a Norm / Variance Floor on SPL Swap-Mirroring**: Adding `||z_pos + z_neg||^2` without a variance or unit-norm constraint lets the encoder collapse amplitude (`user_latent_mean_std` plunged from `0.1586` to `0.0023`). Replace unconstrained Euclidean mirroring with cosine / L2-normalized mirroring plus a variance floor, and keep `consensus_plus_prototype` (`60.16%` on `PRISM`) as a mandatory zero-parameter baseline.
3. **Replace Naive `max(rho_struct, rho_surf)` with Calibrated Dual-View Fusion**: On real `AesCode` vs `curated_distinct`, `dual_visual` (`0.890`) beat both RGB (`0.842`) and Wireframe (`0.738`), and `dual_full` hit `0.985`. Inside `AesCode` alone (`38` gradient+card cliché vs `2` non-cliché), wireframe (`0.750`) pointed strongly right while RGB (`0.118`) dragged `max()` down to `0.237`. Also calibrate `rho_t` against a **mixed external pool** rather than inside an already-95%-slop batch (otherwise rank-normalized `rho_t` correlates near zero with cliché count).
4. **Standardize `loupe` Flags & Separate Findings vs Warnings**: Pilot 0.5B initially merged `124` advisory `warnings` into hard penalties, artificially dragging real `AesCode-358K` pass rate down to `10%`. Separating them in `compute_loupe_vdet` (Pilot 0.5C) restored true pass rates (`57.5%` on `AesCode`, `66.7%` on `curated_distinct` where `craft_00_swiss` and `craft_03_dashboard` had real `cramped-spacing` findings). Always freeze `--wait`, `--viewports`, `--themes`.
5. **Anchor Unit-Sphere SPL Around Prototype + Upgrade Text Backbone (Pilot 0.5C)**: Unit-sphere cosine mirroring + variance floor completely cured amplitude collapse (`std 0.0023 -> 0.122`, `offdiag_cos=0.017`), and craft-matched weighting learned a stronger taste scale (`0.237` vs `0.129`), yet the 64-dim MLP on `bge-small` (33M) still trailed `consensus_plus_prototype` (`58.7%` vs `60.2%`). In Phase 1, switch to a stronger LLM embedding and parameterize SPL as a residual over the direct prototype (`z_u = norm(mean(D_u) + g_psi(D_u))`).
6. **Use Weighted/Geometric Dual-View Fusion (Pilot 0.5C)**: Replacing `max()` with `weighted_0.65` lifted `within_aes` from `0.263` to `0.711` (`aes_vs_cur` **`0.992`**), and `geometric_0.65` reached `0.816` (`aes_vs_cur` `0.983`). Confirm on a larger `AesCode` + `OpenDesign` slice in Phase 1.

## 6. `batten` Harness Integration Contract (4-Tool MCP Interface)

`planish` stays a standalone, pip-installable research/engine package (`research/planish`), while `batten` (`<batten-repo>`) hosts the user-facing multi-agent workspace. Zero PyTorch or vision weights run inside the Bun/Rust `batten` daemon; instead, a planned `templates/agents/frontend-taste.toml` agent role lazy-spawns `loupe mcp` and `planish mcp` through `batten` M3 `McpHub` and hibernates them when idle.

1. `taste_next_pair(workspace_id, context)`: selects a craft-matched A/B UI pair (both passing `loupe` `V_det >= tau_c`) maximizing posterior uncertainty over `z_{u,c}` for fast 2-second visual selection in SolidJS.
2. `taste_record_choice(workspace_id, pair_id, winner, note?)`: updates the workspace-scoped taste latent `z_{u,c}` (stored in `batten` SQLite alongside the project/context).
3. `taste_export_brief(workspace_id, context, dials)`: converts `z_{u,c}` and user dials (density, warmth, `kappa_u`, anti-slop `eta`) into concrete OKLCH tokens, font/radius/spacing rules, 1-2 low-saturation exemplars from `M_canon`, and an explicit negative AI-slop constraint list.
4. `taste_score_render(workspace_id, context, html_or_url)`: calls `loupe` to render and score deterministic Craft + Taste alignment + Slop density, returning structured 3-channel grounded critique patches.

## 7. Phase 1 Findings & Phase 2 Targets

1. **Text Branch (Phase 1A)**: `Qwen/Qwen3-Embedding-0.6B` + prototype-anchored residual unit-sphere SPL (`craft_matched`) beat `consensus_plus_prototype` (`61.53%` vs `61.37%`, contested `54.56%` vs `54.07%`, `offdiag_cos=0.021`, `flip=1.000`), while `PRB` shortcut climbed even higher (`87.53%` pooled). Because gain over `consensus_plus_prototype` is not yet statistically significant (`p=0.920`), Phase 2 should test LoRA fine-tuning rather than frozen embeddings alone.
2. **UI Branch (Phase 1B, `n=120`)**: `PlanishUIEnsemble` (`K=5`, `2.28 MB` safetensors staged locally) beat the no-orth ablation on Craft MAE (`0.1357` vs `0.1429`), Craft AUROC (`0.764` vs `0.753`), uncertainty spread (`0.0107` vs `0.0038`), and style-shift Craft invariance (`0.0054` vs `0.0096`), **but** heavy `orth_loss`/`hsic_loss` (`4.0`, `0.5`) suppressed Taste separation on the tiny CF test set (`ss=1`, `cb=3`). Phase 2 must expand validated counterfactuals (`>= 100` each), tune `orth`/`hsic` weights on validation, add an external canonical archive to lift `within_aes` beyond `0.557`, and only then upload `codepawl/planish` weights to Hugging Face.

## 8. Phase 2A Findings (Scaled Counterfactuals + Supervised Slop Head)

- **v1 baseline (`p2_ss` initial CSS patch)**: `429/432` rendered (`75` clean parents, `145` valid CB, `32/150` valid SS, `CB_test=33`, `SS_test=9`). Val sweep picked direct CF (`orth=0, hsic=0, cb_inv=0.5, ss_craft=1.0`). Test: Craft AUROC `0.894` (MAE `0.125`), CB Taste drift `0.057` vs `0.464` (`p=6.98e-10`), SS Craft diff `0.150`, Disentanglement Ratio `9.28` vs `1.61`, Slop `within_aes` `0.964` vs RGB-only `0.905`, `0.031 ms/page`. Root cause of `118/150` SS failures: `contrast-check` (584 hits from surviving Tailwind backgrounds under forced `fg`) and `cramped-spacing` (563 hits from opaque accent/surface rules on zero-padding links and wrappers).
- **v2 fixed CSS injector (`planish-ss` v2)**: Neutralized non-SVG/non-media backgrounds, exempted icon fonts (`fa-*`, `material-icons`, `lucide`) from `font-family` overrides, restricted `{surface}` to padded containers (`:not(button):not(a)`), kept bare `a` links transparent, and raised CTA selector specificity (`html body button[class*="bg-"]:is(...)`) above Tailwind card rules (`+contrast-check=0`, `+cramped-spacing=0` on 10/10 smoke test).
- **v2 full Phase 2A run (`429/432` rendered, `err=0`, `blank=3`, `145/150` CB, `150/150` SS valid, `CB_test=33`, `SS_test=34`)**:
  - Validation sweep rejected abstract `orth`/`hsic` penalties again: winning config `orth=0.0, hsic=0.0, cb_inv=1.0, ss_craft=2.0` (val `ratio=9.460`, `c_auroc=0.927`, `ss_c=0.0415`).
  - **Craft AUROC**: **`0.982`** (MAE `0.081`) vs ablation `0.978` (MAE `0.083`).
  - **CB Taste drift**: **`0.045`** vs `0.336` ablation (**`7.4x` lower, Wilcoxon `p = 8.64e-8`**).
  - **SS Craft diff**: **`0.041`** vs `0.049` ablation (Wilcoxon **`p = 0.009`**).
  - **SS Taste dist**: **`1.217`** vs `1.371` ablation (`p = 0.532`, n.s., because clean theme flips already separate strongly in SigLIP/palette space).
  - **Disentanglement Ratio**: **`12.74`** vs `3.55` ablation (**`3.59x`**).
  - **Supervised Dual-View Slop Head**: **`0.964`** `within_aes` (vs RGB-only SigLIP **`0.905`**), **`0.976`** all, **`0.980`** `aes_vs_clean` (note: unsupervised `knn_weighted_080` reached `0.990` on this `aes_vs_clean` test split).
  - **Epistemic uncertainty**: `aes 0.0093` vs `cal 0.0032` (`2.96x`).
  - **GPU latency**: **`0.022 ms/page`** (`3.80 MB` `.safetensors`, dry-run verified, HF upload awaits owner approval).

## 9. Phase 2B Findings (Runtime Inference Wiring + Real Human Web & Designer Taste)

- **Runtime Wiring (Track A)**: Implemented lazy-loading `PlanishUIScorer` (`src/planish/inference.py`), local-first checkpoint discovery (`src/planish/hub.py`), and `TasteStore.score_render(..., use_neural=True)` integration with exemplar cosine `u_taste_proxy` + ensemble LCB uncertainty penalty + automatic zero-PyTorch fallback (`17/17` pytest pass with CUDA, `16 passed / 1 skipped` without `transformers`).
- **Real Human Web Preferences (`lmarena-ai/arena-webdev-preferences`, `CC-BY-4.0`)**: Shared Vite pool built **`70/71` eligible pairs (`98.6%` build yield, `33` skipped for unsupported deps like `three`)**. `loupe` rendered **`69` usable pairs (`errors=0`, `blanks=1`, `11` craft-matched)**. Strict `70/30` `session_id`-grouped split (`test=21`, `cm_test=5`, statistically underpowered):
  - `phase2a_v2_frozen_bt`: **`57.14%`** (`cm 60.0%`, McNemar vs craft `p=0.454`, vs SigLIP `p=0.125`).
  - `planish_v02_joint_bt`: `47.62%` (`cm 60.0%`, `p=0.791`).
  - `craft_only_vdet`: `40.48%` (`cm 50.0%`).
  - `raw_siglip_bt`: `38.10%` (`cm 40.0%`).
- **Pro Graphic Designer Private Taste (`purvanshi/TASTE`, `MIT`, `644/644` images, `21,810` pairs, strict `70/30` `prompt_id`-grouped split: `test=6,600`, `contested_test=5,450`)**:
  - `raw_siglip` (768-d): consensus **`62.41%`** (contested `58.61%`) vs **per-designer `z_u` `64.36%` (`p=0.00067`)**, contested **`61.49%` (`+2.88%`, `p=8.95e-6`)**.
  - `phase2a_v2_frozen` (32-d, trained only on 4 CSS themes): consensus `52.11%` (contested `51.45%`), per-designer `52.58%` (`p=0.489`).
  - `planish_v02_joint` (32-d, single global `taste_pref_vec`): consensus jumped to **`62.53%`** (contested `57.93%`) while preserving Phase 2A guardrails (`Craft AUROC 0.981`, `Disentanglement 9.43`, `Slop within_aes 0.964`, `SS Craft diff 0.041`), **but** a single shared `taste_pref_vec` collapsed private per-designer axes (`62.45%`, `p=0.795`).
- **Honest Promotion Gate**: `planish_ui_phase2b_exp.safetensors` was NOT promoted over Phase 2A v2 (`promoted=False`). Next step (Phase 2C): train with **per-evaluator vectors `w_u`** (pluralistic loss instead of 1 global vector) on `TASTE` + scale `arena-webdev-preferences` from `69` to `300-500` rendered pairs.

## 10. Phase 2C, 2D, 2E & `v0.2.0` Dual-Checkpoint HF Release

- **Scaled `lmarena-ai/arena-webdev-preferences` (`CC-BY-4.0`)**: `480` non-tie rows -> `296/297` Vite builds (`99.7%`), `293` usable pairs (`112` craft-matched, `test=89`, `cm_test=34`). `phase2a_v2_frozen_bt` hit **`58.43%`** vs `44.94%` `craft_only_vdet` (`p = 0.0054`).
- **`purvanshi/TASTE` Leakage Audit**: Phase 2B's `prompt_id` split leaked `488/496` test images (`98.39%`, `6,360/6,600` test pairs) across `160` disjoint connected components. All Phase 2C, 2D, and 2E numbers use strict `image_group_id` splits (`0%` overlap, `test=6,570`, `5,400` contested).
- **Phase 2D (`planish_ui_human_taste.safetensors`)**: Frozen CB-whitened (`gamma=500`) pluralistic basis (`20` dims) plus generalized Fisher `SS/CB` vectors (`12` dims) plus `taste_refine` residual (`2,176` params/member). Hit **`59.13%` `proto`** (`56.81%` contested, **`p = 0.0018`** vs 768-d `raw_siglip` `57.40%`) and **`58.46%` `bt_probe`** (`56.06%` contested), beating single-vector ablation (`55.80%`, `p = 7.97e-13`).
- **Phase 2E Block-Split Ablation**: Proved the Pareto floor of one shared 32-d `L2` sphere (`[:20]` kept `58.26%` `proto`, full `[:32]` dropped to `56.56%` and `dis = 5.02`). Shipped **two dedicated `K=5` checkpoints** live at `https://huggingface.co/codepawl/planish` (`planish_ui_permissive.safetensors` + `planish_ui_human_taste.safetensors`).
- **Packaging & Runtime Upgrades**: Bundled `fixtures/calibration/exemplar_embeddings.json` (`12` x `32-d`), enabled HF auto-download with `PLANISH_OFFLINE=1` opt-out, wired 32-d `taste_32d_json` updates into `TasteStore.record_choice` + `anchor_taste_embedding`, and fixed Windows SQLite handle closing in `_connect()`.

## 11. `M_canon` Frontier Bank & Phase 3 Visual A/B (`linear.app`)

- **Real Frontier `M_canon` (`fixtures/calibration/m_canon.json`)**: Captured `15/15` frontier sites (`linear`, `stripe`, `vercel`, `raycast`, `teenage_engineering`, `rauno`, `emilkowalski`, `cursor`, `resend`, `anthropic`, `fly`, `basecamp`, `gumroad`, `poolsuite`, `astro`). Honest distribution-shift finding: when scored without HTML DOM stats (`html_path=None`), the Phase 2A Slop head correctly scored minimal sites low (`emilkowalski 0.002`, `rauno 0.009`, `teenage_engineering 0.030`, `vercel 0.188`) but fired high (`0.91-0.999`) on dense real marketing pages (`linear`, `stripe`, `raycast`, `resend`, `astro`). Phase 4 should retrain Slop without relying on `dom_stats` zeros at URL-only inference.
- **Phase 3 `linear.app` A/B (`research/results/phase3_ab_linear.json`, anchored to live `linear.app` 32-d `z_u`)**:
  - `blind_a` (naive purple SaaS LLM baseline): `v_det=1.000`, `craft_pred=0.9207`, `slop=0.9994`, `u_taste=0.9005`, `total=1.9191`.
  - `planish_r1` (Best-of-N winner): `v_det=1.000`, `craft_pred=0.9710`, **`slop=0.2159`**, **`u_taste=0.9818`**, **`total=2.3206`** (`+0.4015`).
  - `planish_r2` (tighter hero + shadow, caught as regression by scorer): `v_det=1.000`, `craft_pred=0.9478`, `slop=0.7953`, `u_taste=0.9498`, `total=2.0574`.
- **Phase 3B Unbiased Double-Blind A/B (`research/results/phase3b_blind_ab.json`, `8` neutral prompts, frozen `gemini-3.5-flash` `thinkingLevel=minimal`, `0` brand hints)**:
  - Automated metrics vs compute-matched `craft_bon4` (`N=4` + `loupe V_det`): `v_det` `0.892` vs `0.849` (`p=0.563`), `findings` `1.13` vs `1.63` (`p=0.688`), HTML cliché `1.25` vs `2.00` (`p=0.250`, gradient `0.000` vs `0.375`, box-shadow `0.375` vs `1.125`), in-loop `slop_prob` `0.198` vs `0.732` (`p=0.039`), `u_taste` `0.713` vs `0.613` (`p=0.023`), `total` `1.765` vs `1.463` (`p=0.039`), raw SigLIP+DINOv2 Vendi diversity `3.680` vs `3.653` (no mode collapse).
  - **Honest blind human outcome (`primary`, `n=8` vs `craft_bon4`)**: **`4W-3L-1T` (`57.14%` decisive, exact binomial `p=1.000`, statistical tie, `p08` confirmed)**.
  - **Key diagnostic split**: when round-1 Best-of-4 won directly (`p05`, `p06`, `p08`), `planish_guided` scored **`3W-0L-0T`**. When `r2_refined` replaced round 1 (`p01`, `p02`, `p03`, `p04`, `p07`), it dropped to **`1W-3L-1T`**.
  - **Phase 4A priorities**: (1) gate Critique-Refine on `n_findings > 0` instead of always rewriting clean drafts to chase `slop_prob` down to `0.002-0.007`, (2) calibrate `z_u` from real user pairwise choices rather than synthetic catalog targets, (3) expand Slop training beyond dark-indigo `AesCode` to cover light-mode enterprise dashboard slop (`p02`) and URL-only `M_canon` pages without `dom_stats=0` shift, and (4) add layout-hierarchy guidance instead of flat color tokens alone (`p04`).
- **Phase 4A & 4B Frontier Generator (`gemini-4-helium`, `thinkingLevel=medium`)**:
  - **Phase 4A (`research/results/phase4a_frontier_blind_ab.json`, `6` unseen greenfield prompts)**: frontier `helium` was already clean by default and the generic structure-first brief converged visually with the neutral baseline (`cliche` `2.00 -> 0.83`, `loupe_pass` dropped `0.67 -> 0.33` because `slop_prob` outweighed minor findings, `z_user_32d` `LOO=0.143` on 7 cross-domain votes).
  - **Phase 4B (`research/results/phase4b_frontier_rebuild.json`, `4` `M_canon` rebuilds with Google Fonts unlocked, zero screenshots or brand names sent to LLM)**: independent `raw_combined_cos_to_ref` rose `0.640 -> 0.650`, `palette_l1_to_ref` improved `0.113 -> 0.086`, and blind human vote scored **`2W-2L` (`50.0%`, `p=1.000`, won monochrome `linear` and `teenage_engineering`, lost colored `rauno` and `stripe`)**.
  - **Three concrete bugs identified for Phase 4C**: (1) `"serif" in "sans-serif"` substring check forced `"serif-editorial"` on all 4 sites, (2) 8-color PNG quantizing picked muddy colors (`#696956` ink on `rauno`, `#d0c3d1` / `#fe9948` on `stripe`) instead of extracting real computed DOM CSS (`font-family`, body/heading/accent tokens), and (3) frontier LLM still emitted verbose copy and eyebrow pills without a hard penalty/budget.
- **Phase 4C Shared Anti-Slop Engine + Real DOM Rebuild (`src/planish/anti_slop.py`, `research/results/phase4c_dom_rebuild.json`)**:
  - Added pure-stdlib `audit_text_slop` (AI buzzwords, formulaic contrast tropes, filler openers, em-dash overuse, bold-colon bullet essays) and `audit_ui_slop` (eyebrows, pills/chips, pulsing dots, word-count budget, indigo/gradient/shadow clichés), wired into `TasteStore.export_brief` and `TasteStore.score_render`.
  - Objective gains vs reused Phase 4B `helium_craft_bon4` (`N=4`): `loupe_pass` `0.50 -> 0.75`, `v_det` `0.761 -> 0.914`, `findings` `3.50 -> 1.00`, `ui_slop_penalty` `1.000 -> 0.000`, `eyebrows` `2.25 -> 0.00`, `chips` `10.00 -> 0.00`, `words` `396 -> 152`, independent `raw_combined_cos_to_ref` `0.640 -> 0.659`.
  - **Honest blind human outcome**: **`2W-2L` (`50.0%`, `p=1.000`)**, winning `teenage_engineering` and `stripe` (flipped from 4B loss after real DOM `#533afd` + `sans/Inter`). Position-bias note: across 4B+4C, the single rater picked **Left `8/8` times (`p=0.0078`)**, showing quick single-rater judgements saturate when both `gemini-4-helium` arms sit near visual parity. Future evals need multi-rater blind panels or direct screenshot VLM critique loops.
- **Phase 5A, 5B & 5C (`v0.3.0` Closed Visual-Diff -> Craft-Repair Engine)**:
  - **Phase 5A (`research/results/phase5a_vlm_visual.json`, `8` multimodal `gemini-4-helium` calls, `214,351` tokens)**: `vlm_self_visual` (no ref image) kept `pass=0.75`, `v_det=0.914`, `raw_avg=0.645` (`1/4` improved vs 4C). `vlm_ref_visual` (Target `M_canon` + draft PNGs) jumped independent `raw_combined_cos_to_ref` **`0.659 -> 0.819`** (`teenage_engineering +0.314`, `rauno +0.250`, `palette_l1 0.119 -> 0.087`, `3/4` improved).
  - **Phase 5B (`research/results/phase5b_slop_url_retrain.json`, experimental branch checkpoint only)**: froze Craft/Taste (`0.000000` drift) and retrained `slop_head` with `50%` `dom_stats` dropout + `10` train / `5` held-out `M_canon` (`upsample=4x`). Held-out `M_canon` mean slop dropped **`0.628 -> 0.349`** (`FP 3/5 -> 2/5`, `linear 0.945 -> 0.0008`), OOD LLM AUROC rose **`0.583 -> 0.667`**, **but** Phase 2A `within_aes` slipped `0.964 -> 0.917` (full DOM) / `0.917 -> 0.833` (`dom=0`), so production weights stay unchanged until more real sites are collected.
  - **Phase 5C (`research/results/phase5c_visual_craft_repair.json`, `3` surgical multimodal calls, `75,774` tokens)**: closed `rauno` (`6 -> 1 -> 0` findings, `v_det 0.560 -> 0.961`, `raw 0.829 -> 0.820`) and `stripe` (`3 -> 0`, `v_det 0.787 -> 1.000`, `raw 0.729 -> 0.729`). Final 4-site result: **`100%` `loupe` pass, `0.00` findings, `mean_v_det 0.990`, `raw_avg 0.817`, `palette_l1 0.088`, `ui_slop 0.025`, `138.8` words**.
  - **Packaged in `planish v0.3.0`**: added `src/planish/visual_diff.py` (`extract_loupe_finding_details`, `build_visual_diff_packet`), optional `reference_png` / `save_proof_dir` / `max_words` on `TasteStore.score_render` and MCP `taste_score_render`, plus CLI `planish audit-slop` and `planish critique-diff`.
- **Phase 6A + 6B (`v0.4.0` CDP Wide-Gamut Blueprint, CIEDE2000 & Effect/Motion Parity)**:
  - **Live CDP probe finding**: JS `document.styleSheets` was blocked on `41/43` stylesheets on `stripe.com`, while CDP `CSS.getStyleSheetText` (with `DOM.enable` before `CSS.enable`) read `42/43` (`1,969` CSS vars, `25` `@keyframes`). `3/4` frontier sites (`linear.app`, `rauno.me`, `teenage.engineering`) used zero WebGL/canvas; color drift came from missing `oklab`/`lch`/`display-p3` parsing (`72` elements on `linear.app`, orange accent on `rauno.me`) and 5-color sampling missing `#ffff02` (`rauno.me`) and `#0d1738` bands (`stripe.com`).
  - **Benchmark (`research/results/phase6ab_cdp_effect_rebuild.json`, `7` `gemini-4-helium` calls, `175,773` tokens)**: vs Phase 5C `v0.3.0`, `palette_l1` fell **`0.0878 -> 0.0223` (`-74.6%`)**, `recall Delta-E2000` fell **`4.7155 -> 2.2862` (`-51.5%`)**, `symmetric Delta-E2000` fell **`3.5075 -> 2.0445`**, `effect_motion_parity` rose **`0.5755 -> 0.9630`**, `loupe` stayed **`100%` (`0.00` findings)**, and `raw_avg` shifted `0.8169 -> 0.7553` (driven by `teenage_engineering` `0.8476 -> 0.5991` despite `Delta-E2000=0.98`, `parity=0.98`). Blind single-rater vote favored Phase 6A+6B **`3W-1L`** (won `linear`, `teenage_engineering`, `stripe`, lost `rauno`; `12/12` Left bias across 4B/4C/6AB noted).
  - **Packaged in `planish v0.4.0`**: added `src/planish/color_fidelity.py`, `research/scripts/extract_cdp_blueprint.mjs`, `planish audit-color`, and `--allow-reference-effects` on `audit_ui_slop` / `planish audit-slop` (keeps the 4 locked MCP tool names unchanged). Deferred Phase 6C clean-room WebGL shader recreation so `planish` focuses on color/effect grammar plus original taste instead of pixel cloning.
- **Phase 7 (`v0.5.0` Temporal Motion Verifier & Clean-Room WebGL2/3D Sniffer)**:
  - **Showcase & benchmark (`research/results/phase7_motion_webgl_showcase.json`, `9` `gemini-4-helium` calls, `167,566` tokens)**: `stripe_webgl2` compiled real `webgl2` (`2` shaders, `0` errors, `7/8` primitives, `shader_technique_parity 0.8937`, `canvas_is_alive=True` with `23.4%` active pixels, `loupe 1.00 / 0 findings`, `ui_slop 0.0`, `raw_avg 0.7375`). `klangwerk_3d` compiled `webgl2` with `3d_projection_matrix` and Phong/Fresnel lighting (`0` errors, `loupe 1.00 / 0 findings`, OLED animated in idle frames). `Planar` 2-way dial steering achieved `symmetric Delta-E2000 = 7.177` (`warm_editorial` `0` findings vs `stark_tech` `5` spacing warnings).
  - **Packaged in `planish v0.5.0`**: added `src/planish/motion_fidelity.py`, CLI `planish audit-motion`, clean-room WebGL/WebGPU sniffer plus `--motion-dir` and `--record-clip` in `research/scripts/extract_cdp_blueprint.mjs` (4 locked MCP tool names unchanged). Stopped generative 3D demo loop here because raw hand-coded LLM vertex buffers hit a visual ceiling compared with `.glb` scenes authored in `crucible` or Blender.

## 12. Pause / Reopen Criteria

- **Pause / Revise Text Branch** if frozen + fine-tuned representations cannot clear length-only and consensus-only shortcuts by a statistically significant margin on `Personalized-RewardBench` and `PRISM`.
- **Pause / Revise Dual-View Slop** if wireframe DINOv2 + DOM box-tree stats fail to separate templated SaaS clones from distinct layouts better than RGB-only embeddings on real `AesCode` / `OpenDesign` renders.
- **Pause / Revise `U_MAYA`** if high-novelty garbage consistently outranks high-craft distinct pages or if multiplicative decay collapses variance on real archives.
