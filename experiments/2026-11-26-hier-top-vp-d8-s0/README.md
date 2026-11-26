# Top level of the two-level grid world model (theory-notes §15)

Low level (frozen): `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`. Δ = 8, 3 open-loop jumps in the loss, codes in ℝ^8 with SIGReg (λ = 0.05), vp transition, 10000 steps × 16 episodes; data OU ρ = 0.97, σ = 1.0, reflect 0.1.

**Hypothesis:** one top-level jump predicts Δ steps ahead at least as well as Δ low-level steps (so long imagined rollouts get shorter), and the codes are N(0, I)-like.

Held-out mazes, open loop from t = 0, true actions:

| jumps | latent MSE, top | latent MSE, low level j·Δ steps | nothing moves | agent pos err (steps), top | low | agent moved (steps) |
|---|---|---|---|---|---|---|
| 1 (8 steps) | 0.2050 | 0.1345 | 0.4173 | 1.26 | 0.69 | 2.41 |
| 2 (16 steps) | 0.2142 | 0.2383 | 0.4826 | 1.27 | 1.03 | 3.19 |
| 3 (24 steps) | 0.2217 | 0.3533 | 0.5394 | 1.28 | 1.45 | 3.78 |
| 4 (32 steps) | 0.2491 | 0.4339 | 0.5266 | 1.29 | 1.93 | 4.10 |

Codes: SIGReg 2.931 (Gaussian with the same n: 1.130), std 1.03. Position probe error on real latents 0.06 steps.

**Conclusion:** worse than the free top level at every horizon (latent error 0.205 / 0.214 / 0.222 / 0.249 vs 0.136 / 0.156 / 0.185 / 0.209). Its error barely grows, but the agent-position error stays at about 1.27 steps from the first jump on, which looks like blending towards a smeared state (averaging at the top level) rather than tracking the agent. Planning run stopped after 8 episodes in favour of the free top level.
