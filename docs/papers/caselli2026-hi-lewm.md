# Mind the Gap: Promises and Pitfalls of Hierarchical Planning in LeWorldModel (Hi-LeWM)

Caselli, Massafra, Punzo, Lo Sardo, Pantelidis, Bhethanabhotla (University of Amsterdam), 2026. arXiv:2607.12547. **PDF not saved** (arXiv blocked from the sandbox and the VM; save it here as `caselli2026-hi-lewm.pdf`). Notes read 2026-11-25 from the arXiv HTML; paraphrased, numbers as reported (best configuration per offset from a sweep, 3 seeds × 50 episodes, so possibly optimistic).

## What they did

Retrofitted HWM-style hierarchy onto a frozen, pretrained LeWM (JEPA + SIGReg, CEM): a macro-action encoder (32-d) and a high-level predictor (transformer, AdaLN) trained with latent MSE on random waypoints (N = 5, span ≤ 15). 12.5M trainable parameters.

## Findings

- **Naive hierarchy hurts.** PushT success, flat LeWM vs naive Hi-LeWM: d = 25 94.0 vs 89.3; d = 50 52.7 vs 38.7; d = 75 18.0 vs 15.3.
- **Subgoals are the bottleneck, not execution**: with oracle future latents as subgoals the low level reaches 73.3% at d = 50.
- **Planner-induced support mismatch**: high-level CEM finds macro-actions whose *terminal* prediction looks right but whose intermediate subgoals are off-distribution (stage-1 MSE 0.347 under CEM-chosen macro-actions vs 0.081 for true ones). This is planner exploitation (F3) at the top level.
- **Fix: constrain the high-level search to the data.** Candidates = macro-action sequences encoded from real training spans (a bank) + a small residual; CEM refits only the residual. Plus "staged" execution (plan the high level once, advance subgoals on a timer).
- Results (PushT): d = 50 staged constrained 64.0 (+11.3 over flat); d = 75 online constrained 32.7 (+14.7). Staged execution drops to 22.0 at d = 75. OGBCube: small gains, flat baseline doesn't degrade much (less diagnostic).
- Conditional on model scale: HWM with a bigger DINO-WM does better.

## Assessment for third-brain

- The cautionary result for our hierarchy: **the top level must only propose states that are reachable and in-distribution.** Three ways the literature does it: ID-WM (search unit-Gaussian diffusion noise, with a norm penalty), Hi-LeWM (search near a bank of real macro-actions), and (ours to test) a top-level transition that keeps N(0, I) and samples one future rather than averaging.
- Their oracle-subgoal diagnostic is the hierarchy analogue of our `true_head` / `probe_steps` diagnostics: swap one level for the truth.
