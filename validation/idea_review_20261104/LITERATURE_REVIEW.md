# Primary-source check for IDEA_20261104_v2

Checked 2026-11-04. Read-only literature review; no experiment or queue changes.

## CRAFT: confirmed

[Same Scene, Different Task: Skill Alignment for Compositional Generalization in VLAs](https://arxiv.org/html/2610.00524), Tables 1–2, Appendices B.1/B.4/D.4:

- Table 2's all-unchecked auxiliary-loss row is **88.8 demonstrated / 1.9 undemonstrated** for pi0.5 Pick-Place. Architecture and FM stay fixed. The document's row mapping is correct.
- Standard full fine-tuning is **100.0 / 8.4**; complete CRAFT is **99.0 / 84.2**.
- The pi family uses **two shared-backbone passes**. Action experts receive both skill-query and state-query layerwise K/V. Training and inference use the same attention structure. This is already a positive state-input pathway, not subtraction.
- Total queries: 64. pi0.5 Pick-Place uses **48 skill / 16 state**; other reported combinations use 32/32.
- D.4 reports **32/32 and 48/16 similarly effective**, while 16/48 is worse. It does not establish that changing our 32/32 to 48/16 should improve performance.
- The evaluated generalization is recombination of demonstrated constituent skills, not learning entirely undemonstrated primitive actions.

## LangForce: confirmed, including an overlooked ablation

[LangForce: Bayesian Decomposition of Vision Language Action Models via Latent Action Queries](https://arxiv.org/html/2601.15197), Sections 3.2–3.4, Appendix B.5–B.6:

- 64 learned action queries; action decoder consumes query hidden states. Causal ordering makes `[v,Q,l]` instruction-blind and `[v,l,Q]` instruction-conditioned. Inference uses only the posterior branch.
- Both branches receive FM supervision. The total objective weights posterior/prior FM and subtracts an LLR term, implemented through instruction log-probability prediction with a detached baseline. It is not simply PCC's negative action-error objective.
- **Without LLR (beta=0): 61.3%, versus baseline 55.2%; full method: 66.5%.** Thus architecture-without-LLR gains have already been reported. This still includes two supervised FM branches; it is not our joint-two-stream single-FM configuration.
- Query-only, without Bayesian decomposition: **64 queries achieves 57.5%**. Query-only improvements have also been tested.
- These numbers concern **QwenGR00T/Qwen3-VL-4B in SimplerEnv**, not pi0.5.
- Conference acceptance and the earlier BayesianVLA name were not independently verified in this targeted check.

## Interpretation for our project

Continue the simple bottleneck: current behavior results make it worth pursuing. Do not rename inherited architecture into an architectural novelty claim. A defensible project contribution can combine our fine-grained command benchmark, paired behavioral supervision, and evidence identifying when an existing bottleneck works while auxiliary objectives damage execution.

Two statements need qualification in the idea document:

1. An instruction-blind state pathway proves that instruction-caused differences must travel through the skill pathway; it does **not** force the network to use instructions. The skill pathway still sees images.
2. Failure of the current residual/channel recipe does not establish that output correction is fundamentally incapable of changing behavior. It establishes failure of that tested recipe.

The unfinished learning-rate attribution does not block replication. It limits the claim that architecture alone caused the observed improvement. A 48/16 run is a known configuration adjustment, not a new mechanism. Avoid expanding M1–M5 before the existing simple result is confirmed.
