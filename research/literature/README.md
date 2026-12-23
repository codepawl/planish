# Planish Literature Index

Verification status is flagged explicitly:
- **Verified (API/Data)**: metadata, arXiv ID, or parquet schema checked directly in this session.
- **Metadata Only**: title/abstract/venue verified from arXiv/OpenReview search index; full PDF audit still required before paper citations.

## 1. Empirical Aesthetics & Human Taste Foundations

| Work | Key Result | Architectural Implication | Status |
| :--- | :--- | :--- | :--- |
| Leder, Gerger, Dressler, & Schabmann (2016), *Private and Shared Taste in Art and Face Appreciation* | Variance split into noise, shared taste, and private taste; abstract art is ~75% private taste vs ~40% for faces. | Never collapse cultural/design taste into a single scalar score. | Metadata Only |
| Vessel, Maurer, Denker, & Starr (2018), *Stronger shared taste for natural aesthetic domains than for artifacts of human culture* | Natural domains (faces/landscapes) show high agreement; human cultural artifacts (art/architecture) maximize private taste. | Separate Shared Craft (`f_craft`) from Private/Context Taste (`g_t`, `z_{u,c}`). | Metadata Only |
| Reber, Schwarz, & Winkielman (2004), *Processing Fluency and Aesthetic Pleasure* | Perceptual ease (symmetry, contrast, clarity) drives baseline liking. | Supports `V_det` and `f_craft` as non-compensatory floor. | Metadata Only |
| Berlyne (1971) & Hekkert (MAYA: *Most Advanced, Yet Acceptable*) | Inverted-U preference peaking at optimal balance of typicality and novelty. | Motivates Gaussian peak `exp(-(d_novel - kappa_u)^2 / (2 sigma_M^2))`. | Metadata Only |
| Bourdieu (*Distinction*) & Leder/Silvia novice-vs-expert studies | Novices prefer surface fluency; experts tolerate complexity/asymmetry when conceptually grounded. | Evaluate `PARA` and human A/B stratified by expertise level. | Metadata Only |
| Zajonc mere exposure & satiation literature | Repeated exposure shifts items from pleasant novelty to boredom/satiation. | Motivates `rho_t` (population trend saturation) and `rho_u` (user/session memory). | Metadata Only |

## 2. Design, Layout & Aesthetic Benchmarks (2025-2026)

| Work | ID / Repo | Contribution | Status |
| :--- | :--- | :--- | :--- |
| **TASTE** (2026) | `arXiv:2605.20731` / `purvanshi/TASTE` (CC BY 4.0) | 9-criterion graphic design rankings + hallucination flags by 10 pro designers (2 cohorts of 5). | Verified (API/Data in Pilot 0A) |
| **DesignTaste** (Nov 2026) | `arXiv:2611.16442` / `ArtArk-AI/DesignTaste` | 403 award-winning briefs (*100 Beste Plakate* + *ADC 2026*); exposes Creative Originality deficit. | Metadata Only |
| **AesCode / AesCoder** (ICLR 2026) | `arXiv:2510.23272` / `SamuelBang/AesCode-358K` (Apache-2.0) | Large frontend code aesthetics dataset, `OpenDesign`, GRPO-AR consensus reward. | Verified (HF API) |
| **AeSlides** (2026) | `arXiv:2604.22840` / `ympan0508/aeslides` | GRPO + programmatically verifiable layout rewards for slides. | Metadata Only |
| **AesthetiQ** (2025) | `arXiv:2503.00591` | DPO + ViLA judge alignment for graphic layouts (+16-17% Crello/WebUI). | Metadata Only |
| **AesCanvas** (Aug 2026) | `CritiqueCanvas` (519k) + `ContextCanvas` (301) | Shows specialized aesthetic models fail contextual suitability. | Metadata Only |
| **Web Vibe Coding Homogenization** (2026) | Shin et al., UW/MSR | Documents structural, palette, and type homogenization in LLM web design; proposes "productive friction". | Metadata Only |

## 3. Pluralistic Alignment, Personalization & Reward Modeling (2024-2026)

| Work | ID / Repo | Contribution | Status |
| :--- | :--- | :--- | :--- |
| **A Roadmap to Pluralistic Alignment** (ICML 2024) | `arXiv:2402.05070` | Formalizes Overton, Steerable, and Distributional pluralism. | Metadata Only |
| **PAL** (ICLR 2025) | `arXiv:2406.08469` | Ideal-point mixture modeling for heterogeneous preferences and few-shot personalization. | Metadata Only |
| **Universal Aesthetic Alignment Narrows Artistic Expression** (ICML Spotlight) | `arXiv:2512.11883` | Position paper documenting beauty bias and suppression of anti-aesthetic/raw art. | Metadata Only |
| **Personalized RewardBench** (COLM 2026) | `arXiv:2604.07343` / `QiyaoMa/Personalized-RewardBench` (Apache-2.0) | Craft-matched text pairs evaluating user-specific rubrics (SOTA ceiling ~75.9%). | Verified (API/Data in Pilot 0B) |
| **SPL** (ICLR 2026) | `arXiv:2603.12595` | Swap-guided Preference Learning preventing VPL posterior collapse. | Metadata Only |
| **SLOP** (May 2026) | `arXiv:2605.13537` | Sharpened Logarithmic Opinion Pool ("temper + tilt") mitigating reward hacking at inference time. | Metadata Only |
| **PALATE** (Aug 2026) | `arXiv:2608.18622` | Global + category + user-adapter rewards for portrait retouching (72.83% vs 58.06% PickScore). | Metadata Only |

## 4. Steering, Disentanglement & v2 Distillation

| Work | ID / Venue | Contribution | Status |
| :--- | :--- | :--- | :--- |
| **Style Vectors** (2024) | `arXiv:2402.01618` | Activation steering vectors for parametric style control. | Metadata Only |
| **StyliTruth** (Aug 2025) | `arXiv:2508.04530` | Orthogonal deflation separating style from truthfulness to prevent interference collapse. | Metadata Only |
| **Human Eval of Style Vectors** (Jan 2026) | `arXiv:2601.21505` | 7,000+ human ratings auditing activation steering quality trade-offs. | Metadata Only |
| **OPLoRA** (AAAI 2026) | SVD orthogonal-projection LoRA | Protects core capabilities during adaptation (v2 seam). | Metadata Only |
| **SKOP** (May 2026) | `arXiv:2605.06342` | Key-orthogonal projection steering (v2 seam). | Metadata Only |
